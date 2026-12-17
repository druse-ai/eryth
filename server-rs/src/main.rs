//! `eryth-server`: the server without the engine linked in (development and tests). Same arguments as
//! `eryth server`; the engine defaults to an `eryth` binary next to this one.
fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("server") {
        args.remove(0);
    }
    std::process::exit(eryth_server::server_main(&args, false));
}
