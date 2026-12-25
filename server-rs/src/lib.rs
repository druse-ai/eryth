//! eryth's OpenAI-compatible server (a port of server/*.py), linked into the `eryth` binary as a static library:
//! the engine's main() hands `eryth server ...`, `--version` and `--help` to `eryth_server_main`. The server runs
//! the engine as a child process (`<this binary> serve ...`) and speaks docs/protocol.md to it.

/// eprintln! for a server: it goes on when nobody reads its log any more, where eprintln! panics.
macro_rules! note {
    ($($arg:tt)*) => {{
        let _ = std::io::Write::write_all(&mut std::io::stderr(), (format!($($arg)*) + "\n").as_bytes());
    }};
}

mod args;
mod body;
mod chat;
mod constraint;
mod engine;
mod glimmer;
mod harness;
mod loudness;
mod min_tokens;
mod py;
mod report;
mod report_scrub;
mod report_sweep;
mod secure;
mod server;
mod speech;
mod vision;
mod voices;

use std::ffi::{c_char, c_int, CStr};

pub use report::main as report_main;
pub use secure::cli::{clients_main, pair_main};

pub fn server_main(argv: &[String], self_is_engine: bool) -> i32 {
    if let Ok(args::Parsed::Run(a)) = args::parse_args(argv) {
        if !a.harness {
            // `eryth server 2>&1 | tee log`: Ctrl-C ends tee too, and the server still has to stop in order. (The programs
            // the server starts get the signal's default action back: std::process::Command.)
            unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
            if speech::is_breeze_model(&a.model) {
                return speech::run_server(&a, self_is_engine);
            }
        }
    }
    server::main(argv, self_is_engine)
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const HELP: &str = "\
The `eryth` command (druse.ai, https://github.com/druse-ai/eryth).

    eryth server --model DIR [--port 8104 ...]   OpenAI-compatible HTTP server (docs/server.md)
        [--unix PATH] [--tls]                    chats nobody in between can read (docs/secure-channel.md)
    eryth pair, eryth clients                    pair a client with `eryth server --tls`; list and revoke them
    eryth serve --model DIR [--ctx auto]         engine JSON-lines protocol on stdin/stdout (docs/protocol.md)
    eryth --model DIR --ids FILE [--gen N]       one-shot generation from token ids
        [--image FILE]...                        the image for each <|image_pad|> in the ids (docs/vision.md)
        [--preset balanced]                      or fastest, fast-lossy, max-context, exact; each sets context,
                                                 KV cache, drafts. fast-lossy is LOSSY at 4 bits with the MTP
                                                 head, and balanced elsewhere
        [--exact-plain]                          no drafting (default: fast exact decoding with the drafter
                                                 weights found, same tokens as plain greedy decoding)
    eryth presets [--model DIR]                  what each preset means on this Mac, and why
    eryth report [--model DIR] [--quick]         machine, build, model and a drafting-mode sweep as one JSON
                                                 report, for bug and speed issues (docs/report.md)
    eryth drafters --model DIR [--with-dflash]   build the drafter weights from the upstream repos (~20% faster
                                                 decoding, identical output); eryth then finds them by itself
    eryth chip                                   this GPU's key for tune profiles
    eryth tune --model DIR                       per-chip launch tuning (source checkout: tools/autotune.py)
    eryth --version";

/// Entry point for the commands the engine binary delegates: `server ...`, `report ...`, `pair ...`, `clients ...`,
/// `--version`/`-V`, `--help`/`-h`/`help` and no arguments. Returns the exit code.
pub fn cli(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("server") => server_main(&args[1..], true),
        Some("report") => report::main(&args[1..], true),
        Some("pair") => secure::cli::pair_main(&args[1..]),
        Some("clients") => secure::cli::clients_main(&args[1..]),
        Some("-V") | Some("--version") => {
            println!("eryth {VERSION}");
            0
        }
        _ => {
            println!("{HELP}");
            0
        }
    }
}

/// # Safety
/// argv must hold argc valid C strings (main's arguments).
#[no_mangle]
pub unsafe extern "C" fn eryth_server_main(argc: c_int, argv: *const *const c_char) -> c_int {
    let args: Vec<String> =
        (1..argc as isize).map(|i| CStr::from_ptr(*argv.offset(i)).to_string_lossy().into_owned()).collect();
    cli(&args)
}

#[cfg(test)]
mod tests {
    use crate::args::{parse_args, Parsed, USAGE};

    #[test]
    fn presets_include_the_lossy_one() {
        let argv = |p: &str| ["--model", "m", "--preset", p].map(String::from).to_vec();
        match parse_args(&argv("fast-lossy")) {
            Ok(Parsed::Run(a)) => assert_eq!(a.preset.as_deref(), Some("fast-lossy")),
            _ => panic!("--preset fast-lossy refused"),
        }
        assert!(matches!(parse_args(&argv("turbo")), Err(e) if e.contains("fast-lossy")));
        // the usage names it and says when it is lossy and when not; it is never the default
        let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let when = "fast-lossy is LOSSY at 4 bits with the MTP head, and balanced elsewhere";
        assert!(flat(USAGE).contains(when) && flat(crate::HELP).contains(when));
        assert!(USAGE.contains("default: the engine's, balanced"));
    }
}
