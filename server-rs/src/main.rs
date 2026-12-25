//! `eryth-server`: the server without the engine linked in (development and tests). Same arguments as
//! `eryth server` (and `eryth report`, `pair`, `clients`); the engine defaults to an `eryth` binary next to this one.
fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("report") {
        std::process::exit(eryth_server::report_main(&args[1..], false));
    }
    match args.first().map(String::as_str) {
        Some("pair") => std::process::exit(eryth_server::pair_main(&args[1..])),
        Some("clients") => std::process::exit(eryth_server::clients_main(&args[1..])),
        Some("server") => drop(args.remove(0)),
        _ => {}
    }
    std::process::exit(eryth_server::server_main(&args, false));
}
