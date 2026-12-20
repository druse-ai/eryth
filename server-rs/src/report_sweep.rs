//! The sweep of `eryth report`: each drafting mode on the eryth-prompts-v1 2K prompt, greedy, 128 tokens, one
//! engine process per run. The modes, the prompt (each model's tokenizer gives its own ids) and the result row's
//! fields depend on the model's engine (Kind). Untimed warm-up runs come first, one per set of weights the modes read
//! (warmups()), so they are in the page cache before the first timed run. Round k runs the modes in their order
//! starting at mode k (rotated, interleaved), so no mode always runs first or after the same neighbour. Per mode:
//! median, min and max of prefill and decode tok/s over the runs that worked, acceptance (accepted / drafted drafts,
//! all runs), tokens per verify round, and the tokens compared with the plain mode's (the first) of the same round.
//! Only the fields below are read from a run's result row (it also names the host): a row without them, or with
//! another type, is a failed run.

use crate::report::{sha256_hex, Kind};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const GEN: usize = 128;
const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(900);
const RULE: &str = "one untimed warm-up run per set of weights first (the plain mode, --mtp 1, --dflash: the ones \
                    found); per mode: median, min and max over the runs that worked; round k runs the modes starting \
                    at mode k; tokens compared with the plain mode's (the first row) of the same round (null for the \
                    plain mode itself)";

/// The sweep's prompt for a model: eryth-prompts-v1 at length 2048, 1792 token ids on one line, built with the
/// model's tokenizer and chat template (tools/prompt_set/manifest.json, glimmer_manifest.json)
pub(crate) struct Prompt {
    pub name: &'static str,
    pub ids: &'static str,
    pub sha256: &'static str,
}

pub(crate) fn prompt(kind: Kind) -> Prompt {
    match kind {
        Kind::Qwen4 => Prompt {
            name: "eryth-prompts-v1 2K",
            ids: include_str!("../data/eryth-prompts-v1-ids_2048.txt"),
            sha256: "153ca78e76ac3d296beb2769dd70abc80a4f81051a8e67d6e2d786fa48171e87",
        },
        Kind::Glimmer => Prompt {
            name: "eryth-prompts-v1 2K (Muse Glimmer tokenizer)",
            ids: include_str!("../data/eryth-prompts-v1-glimmer-ids_2048.txt"),
            sha256: "13bec8cd68e5a053ddb75b5ae0c5a662cfefb22394ea21ed9fa850d4244a8e73",
        },
    }
}

/// a run's result row as the report reads it
struct RunRow {
    prefill_tps: f64,
    decode_tps: f64,
    /// tokens generated after the first (both engines' `gen`)
    gen: i64,
    /// drafts made and kept (the Qwen4 engine's row; Muse Glimmer's has per-position rates only)
    drafted: Option<i64>,
    accepted: Option<i64>,
    /// verify rounds, when the run drafted
    rounds: Option<i64>,
    preset: String,
    draft: String,
    /// the mode's own claim that its greedy tokens are plain greedy decoding's
    exact: bool,
}

/// the Qwen4 engine's row (src/main.mm)
#[derive(Deserialize)]
struct Qwen4Row {
    prefill_tps: f64,
    decode_tps: f64,
    gen: i64,
    drafted: i64,
    accepted: i64,
    rounds: Option<i64>,
    preset: String,
    settings: Qwen4Settings,
}
#[derive(Deserialize)]
struct Qwen4Settings {
    draft: String,
    exact: bool,
}

/// Muse Glimmer's row (src/glimmer_cli.mm)
#[derive(Deserialize)]
struct GlimmerRow {
    prefill_tps: f64,
    decode_tps: f64,
    gen: i64,
    model_type: String,
    draft: String,
    rounds: Option<i64>,
    knobs: GlimmerKnobs,
}
#[derive(Deserialize)]
struct GlimmerKnobs {
    /// the smallest verify pass run as tensor-op tiles; 0: every verify pass is bit-identical to decode passes
    fast_verify: i64,
}

fn parse_row(kind: Kind, line: &str) -> Result<RunRow, String> {
    let e = |e: serde_json::Error| format!("result row: {e}");
    match kind {
        Kind::Qwen4 => {
            let r: Qwen4Row = serde_json::from_str(line).map_err(e)?;
            Ok(RunRow { prefill_tps: r.prefill_tps, decode_tps: r.decode_tps, gen: r.gen, drafted: Some(r.drafted),
                        accepted: Some(r.accepted), rounds: r.rounds, preset: r.preset, draft: r.settings.draft,
                        exact: r.settings.exact })
        }
        Kind::Glimmer => {
            let r: GlimmerRow = serde_json::from_str(line).map_err(e)?;
            if r.model_type != "muse_glimmer" {
                return Err(format!("result row: model_type {:?}, not muse_glimmer", r.model_type));
            }
            if !matches!(r.draft.as_str(), "none" | "dflash") || (r.draft == "dflash") != r.rounds.is_some() {
                return Err(format!("result row: draft {:?} with rounds {:?}", r.draft, r.rounds));
            }
            // docs/muse-glimmer-dflash.md: plain decode, or drafted with every verify pass as decode passes
            let exact = r.draft == "none" || r.knobs.fast_verify == 0;
            Ok(RunRow { prefill_tps: r.prefill_tps, decode_tps: r.decode_tps, gen: r.gen, drafted: None, accepted: None,
                        rounds: r.rounds, preset: "none".into(), draft: r.draft, exact })
        }
    }
}

/// the modes that read each set of weights first: the model, the MTP head, the DFlash drafter
fn warmups(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Qwen4 => &["--exact-plain", "--mtp 1", "--dflash"],
        Kind::Glimmer => &["plain", "--dflash"],
    }
}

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

/// The modes for a model, the plain one (no drafting) first. Qwen4: `--exact-plain`, the default (the preset), the
/// MTP and DFlash modes found. Muse Glimmer (its CLI drafts only with `--dflash DIR`): plain, then with the drafter
/// its server's default (DFlash 2 and prompt lookup, tensor-op verify where the GPU has it), without prompt lookup,
/// and with bit-identical verify.
fn modes(kind: Kind, mtp: bool, dflash: Option<&Path>) -> Vec<Mode> {
    let m = |name: &str, args: &[&str]| Mode {
        name: name.into(),
        args: args.iter().map(|s| s.to_string()).collect(),
        shown: args.iter().map(|s| s.to_string()).collect(),
    };
    // --dflash DIR and more flags, the dir shown as <dflash>
    let df = |name: &str, more: &[&str], d: &Path| Mode {
        name: name.into(),
        args: ["--dflash".to_string(), d.to_string_lossy().into_owned()]
            .into_iter()
            .chain(more.iter().map(|s| s.to_string()))
            .collect(),
        shown: ["--dflash", "<dflash>"].iter().chain(more).map(|s| s.to_string()).collect(),
    };
    match kind {
        Kind::Qwen4 => {
            let mut v = vec![m("--exact-plain", &["--exact-plain"]), m("default", &[])];
            if mtp {
                v.extend([m("--mtp 1", &["--mtp", "1"]), m("--mtp 2", &["--mtp", "2"]), m("--mtp 3", &["--mtp", "3"])]);
            }
            if let Some(d) = dflash {
                v.push(df("--dflash", &[], d));
                if mtp {
                    v.push(df("--draft auto", &["--draft", "auto"], d));
                }
            }
            v
        }
        Kind::Glimmer => {
            let mut v = vec![m("plain", &[])];
            if let Some(d) = dflash {
                v.extend([
                    df("--dflash", &[], d),
                    df("--dflash --pld 0", &["--pld", "0"], d),
                    df("--dflash --fast-verify 0", &["--fast-verify", "0"], d),
                ]);
            }
            v
        }
    }
}

/// A temp dir removed when dropped.
struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn one_run(engine: &[String], model: &Path, kind: Kind, ids: &Path, mode: &Mode, out: &Path) -> Result<Run, String> {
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
    let row = parse_row(kind, line)?;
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
    let sum = |f: fn(&RunRow) -> Option<i64>| ok.iter().map(|r| f(&r.row)).sum::<Option<i64>>().unwrap_or(0);
    let (drafted, accepted) = (sum(|r| r.drafted), sum(|r| r.accepted));
    // tokens per verify round over the runs that drafted
    let (gen, rounds) = ok.iter().filter_map(|r| r.row.rounds.filter(|&n| n > 0).map(|n| (r.row.gen, n)))
        .fold((0, 0), |(g, n), (a, b)| (g + a, n + b));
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
        "tokens_per_round": (rounds > 0).then(|| (gen as f64 / rounds as f64 * 100.0).round() / 100.0),
        "tokens": first.map(|r| r.tokens.len()),
        "tokens_sha256": first.map(|r| sha256_hex(r.text.as_bytes()).unwrap_or_default()),
        "same_tokens_every_run": first.map(|f| ok.iter().all(|r| r.tokens == f.tokens)),
        "matches_exact_plain": (compared > 0).then_some(diff.is_none()),
        "first_diff": diff,
        "claims_exact": first.map(|r| r.row.exact),
        "preset": first.map(|r| r.row.preset.clone()),
        "draft": first.map(|r| r.row.draft.clone()),
        "errors": errors,
    })
}

pub fn skipped(kind: Kind, why: &str) -> Value {
    let p = prompt(kind);
    json!({"skipped": why, "prompt": p.name, "prompt_sha256": p.sha256,
           "prompt_tokens": p.ids.split_whitespace().count(), "gen": GEN, "repeats": 0, "rule": RULE, "rows": []})
}

/// `repeats` rounds of every mode found for this model
pub fn run_sweep(engine: &[String], model: &Path, kind: Kind, mtp: bool, dflash: Option<&Path>, repeats: usize) -> Value {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let tmp = TempDir(std::env::temp_dir().join(format!("eryth-report-{}-{stamp}", std::process::id())));
    if let Err(e) = std::fs::create_dir_all(&tmp.0).and_then(|_| std::fs::write(tmp.0.join("ids.txt"), prompt(kind).ids)) {
        return skipped(kind, &format!("cannot write the prompt to a temp dir: {e}"));
    }
    let ids = tmp.0.join("ids.txt");
    let ms = modes(kind, mtp, dflash);
    let n = ms.len();
    let mut runs: Vec<Vec<Result<Run, String>>> = (0..n).map(|_| Vec::new()).collect();
    // a failed warm-up is in its mode's errors, not in its runs
    let mut warm_errs: Vec<Option<String>> = vec![None; n];
    for (k, m) in ms.iter().enumerate().filter(|(_, m)| warmups(kind).contains(&m.name.as_str())) {
        eprintln!("[eryth report] warm-up run (untimed): {}", m.name);
        let out = tmp.0.join(format!("tok-warmup-{k}.txt"));
        warm_errs[k] = one_run(engine, model, kind, &ids, m, &out).err().map(|e| format!("warm-up: {e}"));
    }
    for round in 0..repeats {
        for i in 0..n {
            let k = (i + round) % n;
            eprintln!("[eryth report] run {}/{}: {}", round * n + i + 1, repeats * n, ms[k].name);
            let out = tmp.0.join(format!("tok-{k}-{round}.txt"));
            runs[k].push(one_run(engine, model, kind, &ids, &ms[k], &out));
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
    let mut v = skipped(kind, "");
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
        let ok = r#"{"prefill_tps": 1, "decode_tps": 2.5, "gen": 127, "drafted": 3, "accepted": 2, "preset": "balanced",
                     "settings": {"draft": "mtp", "exact": true}, "machine": "h"}"#;
        assert!(parse_row(Kind::Qwen4, ok).is_ok());
        assert!(parse_row(Kind::Qwen4, &ok.replace("2.5", "\"2.5\"")).is_err());
        assert!(parse_row(Kind::Qwen4, &ok.replace("\"drafted\": 3,", "")).is_err());
        assert!(parse_row(Kind::Qwen4, &ok.replace("true", "1")).is_err());
        assert!(parse_row(Kind::Glimmer, ok).is_err(), "a Qwen4 row is not Muse Glimmer's");
    }

    #[test]
    fn glimmer_rows_and_their_exactness() {
        // src/glimmer_cli.mm's row: knobs.fast_verify is the smallest tensor-op verify pass, 0 when none is
        let row = |draft: &str, rounds: &str, fv: i64| {
            format!(r#"{{"prefill_tps": 989.4, "decode_tps": 97.5, "gen": 127, "model_type": "muse_glimmer",
                         "draft": "{draft}", {rounds} "knobs": {{"mvnsg": 2, "fast_verify": {fv}, "spin": ""}}}}"#)
        };
        let plain = parse_row(Kind::Glimmer, &row("none", "", 0)).unwrap();
        assert!(plain.exact && plain.rounds.is_none() && plain.preset == "none");
        let fast = parse_row(Kind::Glimmer, &row("dflash", r#""rounds": 26,"#, 6)).unwrap();
        assert_eq!((fast.exact, fast.rounds, fast.drafted), (false, Some(26), None), "tensor-op verify is not exact");
        assert!(parse_row(Kind::Glimmer, &row("dflash", r#""rounds": 26,"#, 0)).unwrap().exact, "--fast-verify 0");
        assert!(parse_row(Kind::Glimmer, &row("none", "", 6)).unwrap().exact, "no drafting verifies nothing");
        assert!(parse_row(Kind::Glimmer, &row("dflash", "", 0)).is_err(), "a drafted row has its rounds");
        assert!(parse_row(Kind::Glimmer, &row("mtp", "", 0)).is_err());
        assert!(parse_row(Kind::Glimmer, &row("none", "", 0).replace("muse_glimmer", "qwen4_moe")).is_err());
        assert!(parse_row(Kind::Glimmer, &row("none", "", 0).replace("\"fast_verify\": 0", "\"fast_verify\": false")).is_err());
    }

    #[test]
    fn modes_follow_the_model_and_the_drafters_found() {
        let names = |m: Vec<Mode>| m.into_iter().map(|m| m.name).collect::<Vec<_>>();
        let (q, g, d) = (Kind::Qwen4, Kind::Glimmer, Some(Path::new("/d")));
        assert_eq!(names(modes(q, false, None)), ["--exact-plain", "default"]);
        assert_eq!(names(modes(q, true, None)).len(), 5);
        assert_eq!(names(modes(q, true, d)), ["--exact-plain", "default", "--mtp 1", "--mtp 2", "--mtp 3", "--dflash", "--draft auto"]);
        assert_eq!(modes(q, false, d)[2].shown, ["--dflash", "<dflash>"]);
        assert_eq!(names(modes(g, false, None)), ["plain"]);
        let gm = modes(g, true, d);
        assert_eq!(names(modes(g, true, d)), ["plain", "--dflash", "--dflash --pld 0", "--dflash --fast-verify 0"]);
        assert!(gm[0].args.is_empty(), "the Glimmer CLI decodes plainly without --dflash");
        assert_eq!(gm[3].args, ["--dflash", "/d", "--fast-verify", "0"]);
        assert_eq!(gm[2].shown, ["--dflash", "<dflash>", "--pld", "0"]);
        // a mode with flags is named by them (the dir left out; --draft auto implies --dflash)
        for m in modes(q, true, d).iter().chain(&gm).filter(|m| !m.shown.is_empty()) {
            assert_eq!(m.name, m.shown.join(" ").replace(" <dflash>", "").replace("--dflash --draft", "--draft"));
        }
        let warmed = |k: Kind, m: Vec<Mode>| m.into_iter().map(|m| m.name).filter(|n| warmups(k).contains(&n.as_str())).count();
        assert_eq!((warmed(q, modes(q, false, None)), warmed(q, modes(q, true, None)), warmed(q, modes(q, true, d))),
                   (1, 2, 3), "every warm-up names a mode");
        assert_eq!((warmed(g, modes(g, false, None)), warmed(g, modes(g, false, d))), (1, 2));
    }

    #[test]
    fn exact_plain_is_not_compared_with_itself() {
        let run = |t: Vec<i64>| {
            let row = RunRow { prefill_tps: 1.0, decode_tps: 2.0, gen: 2, drafted: Some(0), accepted: Some(0), rounds: None,
                               preset: "exact".into(), draft: "none".into(), exact: true };
            Ok(Run { row, text: String::new(), tokens: t })
        };
        let ms = modes(Kind::Qwen4, false, None);
        let plain = [Some(vec![1, 2, 3])];
        let p = summarize(&ms[0], &[run(vec![1, 2, 3])], None);
        assert_eq!((&p["matches_exact_plain"], &p["first_diff"]), (&Value::Null, &Value::Null));
        let d = summarize(&ms[1], &[run(vec![1, 9, 3])], Some(&plain));
        assert_eq!((&d["matches_exact_plain"], &d["first_diff"]), (&json!(false), &json!(1)));
    }

    #[test]
    fn tokens_per_round_and_acceptance_over_the_runs() {
        let run = |gen: i64, rounds: Option<i64>, drafted: Option<i64>| {
            let row = RunRow { prefill_tps: 1.0, decode_tps: 2.0, gen, drafted, accepted: drafted.map(|d| d / 2), rounds,
                               preset: "none".into(), draft: "dflash".into(), exact: false };
            Ok(Run { row, text: String::new(), tokens: vec![1] })
        };
        let ms = modes(Kind::Glimmer, false, None);
        let r = summarize(&ms[0], &[run(127, Some(25), None), run(127, Some(35), None), Err("exit 1".into())], None);
        assert_eq!((&r["tokens_per_round"], &r["acceptance"]), (&json!(4.23), &Value::Null), "254 tokens in 60 rounds");
        let r = summarize(&ms[0], &[run(127, None, Some(0))], None);
        assert_eq!((&r["tokens_per_round"], &r["acceptance"]), (&Value::Null, &Value::Null), "no rounds, no drafts");
        let r = summarize(&ms[0], &[run(127, Some(50), Some(100))], None);
        assert_eq!((&r["tokens_per_round"], &r["acceptance"]), (&json!(2.54), &json!(0.5)));
    }
}
