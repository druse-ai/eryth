//! `eryth pair` and `eryth clients` (docs/secure-channel.md, Other Mac).

use super::pairing::{host_part, pairing_string, split_address, valid_name, LIFE};
use super::store::{encode, now, random, Pending, Store};
use std::net::{IpAddr, Ipv4Addr};

const PAIR: &str = "\
usage: eryth pair [--name NAME] [--address HOST:PORT] [--secure-dir DIR]
       eryth pair --cancel [--secure-dir DIR]

Prints a pairing string for one client of `eryth server --tls` (docs/secure-channel.md). It works once, for 10 minutes.
  --name NAME          what `eryth clients` calls the client (default: the name it gives itself)
  --address HOST:PORT  where the client reaches the server (default: the running server's address)
  --cancel             withdraw the pending pairing string";

const CLIENTS: &str = "\
usage: eryth clients [--secure-dir DIR]
       eryth clients revoke FINGERPRINT|NAME [--secure-dir DIR]

Lists the clients paired with `eryth server --tls`, or revokes one: its connections close and its prompt cache is purged.";

fn finish(r: Result<(), String>, usage: &str) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) if e.is_empty() => {
            println!("{usage}");
            0
        }
        Err(e) => {
            eprintln!("eryth: {e}");
            1
        }
    }
}

/// The options of one command, as (flag, value) by the flags' table; what is not a flag goes to `words`. A word after
/// `revoke` is never a flag: a fingerprint may start with a dash. Err(""): help was asked for.
fn options(argv: &[String], known: &[(&str, bool)]) -> Result<(Vec<(String, String)>, Vec<String>), String> {
    let (mut out, mut words) = (vec![], vec![]);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        if words.last().is_some_and(|w| w == "revoke") || !a.starts_with('-') {
            words.push(a.clone());
            continue;
        }
        if a == "-h" || a == "--help" {
            return Err(String::new());
        }
        let (flag, inline) = a.split_once('=').map_or((a.as_str(), None), |(f, v)| (f, Some(v.to_string())));
        let Some((_, takes)) = known.iter().find(|(f, _)| *f == flag) else { return Err(format!("unknown option {a}")) };
        let value = match (takes, inline) {
            (true, Some(v)) => v,
            (true, None) => it.next().cloned().ok_or_else(|| format!("{flag} needs a value"))?,
            (false, None) => String::new(),
            (false, Some(_)) => return Err(format!("{flag} takes no value")),
        };
        out.push((flag.to_string(), value));
    }
    Ok((out, words))
}

fn get<'a>(o: &'a [(String, String)], k: &str) -> Option<&'a str> {
    o.iter().rev().find(|(f, _)| f == k).map(|(_, v)| v.as_str())
}

/// This Mac's IPv4 addresses, without loopback and link-local ones.
fn addresses() -> Vec<Ipv4Addr> {
    let mut out = vec![];
    let mut first: *mut libc::ifaddrs = std::ptr::null_mut();
    if unsafe { libc::getifaddrs(&mut first) } != 0 {
        return out;
    }
    let mut p = first;
    while !p.is_null() {
        let i = unsafe { &*p };
        if !i.ifa_addr.is_null() && unsafe { (*i.ifa_addr).sa_family } as i32 == libc::AF_INET {
            let a = unsafe { std::ptr::read_unaligned(i.ifa_addr as *const libc::sockaddr_in) };
            let a = Ipv4Addr::from(u32::from_be(a.sin_addr.s_addr));
            if !a.is_loopback() && !a.is_link_local() && !out.contains(&a) {
                out.push(a);
            }
        }
        p = i.ifa_next;
    }
    unsafe { libc::freeifaddrs(first) };
    out
}

fn pair(argv: &[String]) -> Result<(), String> {
    let known = [("--name", true), ("--address", true), ("--secure-dir", true), ("--cancel", false)];
    let (o, words) = options(argv, &known)?;
    if let Some(w) = words.first() {
        return Err(format!("unexpected {w:?}; see eryth pair --help"));
    }
    let store = Store::open(get(&o, "--secure-dir"))?;
    if get(&o, "--cancel").is_some() {
        println!("{}", if store.cancel_pairing()? { "pairing withdrawn" } else { "no pairing is pending" });
        return Ok(());
    }
    let name = get(&o, "--name").map(str::trim);
    if name.is_some_and(|n| !valid_name(n)) {
        return Err("--name: 1 to 64 printable ASCII characters".into());
    }
    let mut others = vec![];
    let (host, port) = match get(&o, "--address") {
        Some(a) => split_address(a).map_err(|e| format!("--address: {e}"))?,
        None => {
            let r = store.running().ok_or(
                "no server is running with this --secure-dir; start `eryth server --tls`, or give --address HOST:PORT",
            )?;
            if r.host.parse::<IpAddr>().is_ok_and(|a| a.is_unspecified()) {
                let mut mine = addresses();
                if mine.is_empty() {
                    return Err("this Mac has no network address; give --address HOST:PORT".into());
                }
                let first = mine.remove(0);
                others = mine;
                (first.to_string(), r.port)
            } else {
                (host_part(&r.host)?, r.port)
            }
        }
    };
    let id = store.identity()?;
    let (secret, t) = (encode(&random::<18>()), now());
    store.start_pairing(&Pending {
        version: 1,
        secret: secret.clone(),
        created: t,
        expires: t + LIFE,
        name: name.map(String::from),
    })?;
    eprintln!("Give this to one client. It works once, for {} minutes; until then treat it like a password:\n", LIFE / 60);
    println!("{}", pairing_string(&host, port, &id.fingerprint, &secret));
    eprintln!("\n`eryth clients` then lists the client.");
    if !others.is_empty() {
        let l: Vec<String> = others.iter().map(|a| format!("{a}:{port}")).collect();
        eprintln!("If the client cannot reach {host}, run this again with --address and one of: {}", l.join(", "));
    }
    if host == "localhost" || host.starts_with("127.") || host == "[::1]" {
        eprintln!("The server listens on {host} only: start it with --host 0.0.0.0 to reach it from another Mac.");
    }
    Ok(())
}

fn date(t: u64) -> String {
    let mut buf = [0u8; 32];
    let n = unsafe {
        let t = t as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        libc::strftime(buf.as_mut_ptr().cast(), buf.len(), c"%Y-%m-%d %H:%M".as_ptr(), &tm)
    };
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

fn clients(argv: &[String]) -> Result<(), String> {
    let (o, words) = options(argv, &[("--secure-dir", true)])?;
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let store = Store::open(get(&o, "--secure-dir"))?;
    match words[..] {
        [] => {
            println!("server {}", encode(&store.identity()?.fingerprint));
            let all = store.clients()?;
            for c in &all {
                println!("{}  {}  {}", c.fingerprint, date(c.added), c.name);
            }
            if all.is_empty() {
                println!("no paired clients");
            }
            Ok(())
        }
        ["revoke", which] => {
            let c = store.revoke(which)?;
            println!("revoked {} ({})", c.fingerprint, c.name);
            Ok(())
        }
        _ => Err("see eryth clients --help".into()),
    }
}

pub fn pair_main(argv: &[String]) -> i32 {
    finish(pair(argv), PAIR)
}

pub fn clients_main(argv: &[String]) -> i32 {
    finish(clients(argv), CLIENTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fingerprint_may_start_with_a_dash() {
        let v = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let known = [("--secure-dir", true)];
        let (o, w) = options(&v("--secure-dir /d revoke -abc"), &known).unwrap();
        assert_eq!((get(&o, "--secure-dir"), w), (Some("/d"), v("revoke -abc")));
        let (o, w) = options(&v("revoke --help --secure-dir=/d"), &known).unwrap();
        assert_eq!((get(&o, "--secure-dir"), w), (Some("/d"), v("revoke --help")));
        assert!(options(&v("-abc"), &known).is_err() && options(&v("--secure-dir"), &known).is_err());
    }
}
