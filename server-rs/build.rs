//! Sets ERYTH_COMMIT for `eryth report`: $ERYTH_COMMIT if set, else the checkout's commit (12 hex digits), else
//! empty (a build outside a git checkout, from a source archive).
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let dir = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let o = Command::new("git").args(args).current_dir(dir).output().ok()?;
    let s = String::from_utf8(o.stdout).ok()?.trim().to_string();
    (o.status.success() && !s.is_empty()).then_some(s)
}

fn main() {
    println!("cargo:rerun-if-env-changed=ERYTH_COMMIT");
    let commit = match std::env::var("ERYTH_COMMIT") {
        Ok(c) if !c.is_empty() => c,
        _ => git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_default(),
    };
    // rebuild when HEAD moves: HEAD itself, the branch it points to, and packed refs
    let mut watch = vec!["HEAD".to_string(), "packed-refs".to_string()];
    watch.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for w in watch {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", &w]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    println!("cargo:rustc-env=ERYTH_COMMIT={commit}");
}
