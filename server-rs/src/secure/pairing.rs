//! Pairing (docs/secure-channel.md, Pairing string and What a client does): a one-time secret goes from the server's
//! terminal to the client, which proves it over a connection to the server key named beside it.

use super::store::{encode, fingerprint, Paired, Pending, Store};
use super::tls::{client_certificate, ClientKey};
use aws_lc_rs::hmac;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

/// seconds a secret is good for
pub const LIFE: u64 = 600;
/// a pairing request is at most this long
pub const MAX_REQUEST: usize = 4096;
const MAX_NAME: usize = 64;

/// The host as it stands in a pairing string: an IPv6 address gets its brackets.
pub fn host_part(host: &str) -> Result<String, String> {
    let h = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    if h.parse::<std::net::Ipv6Addr>().is_ok() {
        return Ok(format!("[{h}]"));
    }
    if !h.is_empty() && h.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-') {
        return Ok(h.to_string());
    }
    Err(format!("{host:?} is not an address or a host name"))
}

/// HOST:PORT, [IPV6]:PORT
pub fn split_address(s: &str) -> Result<(String, u16), String> {
    let bad = || format!("{s:?} is not HOST:PORT");
    let (h, p) = s.rsplit_once(':').ok_or_else(bad)?;
    if h.contains(':') && !h.starts_with('[') {
        return Err(bad());
    }
    let port = p.parse::<u16>().ok().filter(|p| *p > 0).ok_or_else(bad)?;
    Ok((host_part(h)?, port))
}

pub fn pairing_string(host: &str, port: u16, server: &[u8; 32], secret: &str) -> String {
    format!("eryth-pair:1:{host}:{port}:{}:{secret}", encode(server))
}

/// A name for a client: 1 to 64 printable ASCII characters, none of them a space at either end.
pub fn valid_name(s: &str) -> bool {
    (1..=MAX_NAME).contains(&s.len()) && s.bytes().all(|b| (0x20..0x7f).contains(&b)) && s.trim() == s
}

fn proof_text(server: &[u8; 32], client: &[u8; 32]) -> String {
    format!("eryth-pair-1\n{}\n{}\n", encode(server), encode(client))
}

/// Whether `proof` is the HMAC of both keys under the pending secret (compared in constant time).
fn proves(p: &Pending, server: &[u8; 32], client: &[u8; 32], proof: &[u8]) -> bool {
    let Some(secret) = super::store::decode::<18>(&p.secret) else { return false };
    let key = hmac::Key::new(hmac::HMAC_SHA256, &secret);
    hmac::verify(&key, proof_text(server, client).as_bytes(), proof).is_ok()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    public_key: String,
    proof: String,
    name: Option<String>,
}

/// POST /v1/pair: the status and body of the reply, and the client it added.
pub fn answer(store: &Store, server: &[u8; 32], body: &[u8]) -> (u16, Value, Option<Paired>) {
    let error = |code: u16, message: &str, etype: &str| {
        (code, json!({"error": {"code": code, "message": message, "type": etype}}), None)
    };
    let bad = |m: &str| error(400, m, "invalid_request_error");
    let Ok(r) = serde_json::from_slice::<Request>(body) else {
        return bad("expected a JSON object with the strings public_key, proof and, if wanted, name");
    };
    let Some(key) = STANDARD.decode(&r.public_key).ok().and_then(|k| ClientKey::parse(&k)) else {
        return bad("public_key must be a P-256 public key (DER SubjectPublicKeyInfo) in base64");
    };
    let name = r.name.as_deref().map(str::trim).filter(|n| !n.is_empty());
    if name.is_some_and(|n| !valid_name(n)) {
        return bad("name must be at most 64 printable ASCII characters");
    }
    let client = fingerprint(&key.spki);
    if client == *server {
        return bad("public_key is the server's own");
    }
    let proof = URL_SAFE_NO_PAD.decode(&r.proof).unwrap_or_default();
    // made first: once the secret is spent, nothing may fail
    let Ok(cert) = client_certificate(&key) else { return error(500, "no certificate could be made", "server_error") };
    match store.pair(&client, name, |p| proves(p, server, &client, &proof)) {
        Ok(c) => {
            let cert = super::store::cert_pem(&cert);
            (200, json!({"fingerprint": c.fingerprint, "name": c.name, "certificate": cert}), Some(c))
        }
        Err(None) => error(403, "pairing refused", "permission_error"),
        Err(Some(e)) => {
            crate::server::log(&format!("pairing failed: {e}"));
            error(500, "the server could not save the pairing", "server_error")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::store::{decode, now, tests::temp};
    use super::*;

    const SERVER: &str = "fkesM3nn-gPNR9bWooinxS4CAjjxDymaxwbF7RnyRWY";
    const CLIENT: &str = "oYrcZjv-NPtqtAlpLaMPTMtcCxqDYiabys5_DKW1og4";
    const CLIENT_KEY: &str = "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEFQN/wQMsF+pNugTbFfBcBcMHzueoycIUETOWaRvjFJu5tH8gaTkZfGFxOC54rJhF6yrmESL+1NF8WlLynRETeg==";
    const SECRET: &str = "AAECAwQFBgcICQoLDA0ODxAR";
    const PROOF: &str = "zunawbVtHI1ZUj0BC73zpPoqx3iwaARsxmUvrwbqqHM";

    fn pending() -> Pending {
        Pending { version: 1, secret: SECRET.into(), created: now(), expires: now() + LIFE, name: None }
    }

    /// The vectors of docs/secure-channel.md.
    #[test]
    fn documented_vectors() {
        let doc = include_str!("../../../docs/secure-channel.md");
        for v in [SERVER, CLIENT, CLIENT_KEY, SECRET, PROOF] {
            assert!(doc.contains(v), "{v} is not in the doc");
        }
        let server = decode::<32>(SERVER).unwrap();
        let key = ClientKey::parse(&STANDARD.decode(CLIENT_KEY).unwrap()).unwrap();
        assert_eq!(encode(&fingerprint(&key.spki)), CLIENT);
        let s = pairing_string("192.0.2.7", 8443, &server, SECRET);
        assert!(doc.contains(&format!("\n  {s}\n")), "{s}");
        assert!(proves(&pending(), &server, &fingerprint(&key.spki), &URL_SAFE_NO_PAD.decode(PROOF).unwrap()));
    }

    #[test]
    fn a_proof_is_for_one_secret_and_two_keys() {
        let (server, client) = (decode::<32>(SERVER).unwrap(), decode::<32>(CLIENT).unwrap());
        let proof = URL_SAFE_NO_PAD.decode(PROOF).unwrap();
        assert!(!proves(&pending(), &[0; 32], &client, &proof), "another server");
        assert!(!proves(&pending(), &server, &[0; 32], &proof), "another client");
        assert!(!proves(&pending(), &server, &client, &proof[..31]) && !proves(&pending(), &server, &client, &[]));
        let other = Pending { secret: encode(&[1; 18]), ..pending() };
        assert!(!proves(&other, &server, &client, &proof), "another secret");
        let short = Pending { secret: "".into(), ..pending() };
        assert!(!proves(&short, &server, &client, &proof));
    }

    #[test]
    fn pairs_once() {
        let t = temp();
        t.0.start_pairing(&pending()).unwrap();
        let server = decode::<32>(SERVER).unwrap();
        let body = |proof: &str| json!({"public_key": CLIENT_KEY, "proof": proof, "name": " my mac "}).to_string();
        let wrong = encode(&[9; 32]);
        assert_eq!(answer(&t.0, &server, body(&wrong).as_bytes()).0, 403);
        let (code, v, c) = answer(&t.0, &server, body(PROOF).as_bytes());
        assert_eq!((code, v["fingerprint"].as_str(), v["name"].as_str()), (200, Some(CLIENT), Some("my mac")));
        assert!(v["certificate"].as_str().unwrap().starts_with("-----BEGIN CERTIFICATE-----\n"));
        assert_eq!(t.0.clients().unwrap(), [c.unwrap()]);
        let (again, refused) = (answer(&t.0, &server, body(PROOF).as_bytes()), answer(&t.0, &server, body(&wrong).as_bytes()));
        assert_eq!((again.0, &again.1), (403, &refused.1), "used and wrong look the same");
    }

    #[test]
    fn malformed_requests() {
        let t = temp();
        t.0.start_pairing(&pending()).unwrap();
        for body in [
            "".to_string(),
            "[]".into(),
            json!({"public_key": CLIENT_KEY}).to_string(),
            json!({"public_key": 1, "proof": PROOF}).to_string(),
            json!({"public_key": "AAAA", "proof": PROOF}).to_string(),
            json!({"public_key": CLIENT_KEY, "proof": PROOF, "name": "line\nbreak"}).to_string(),
            json!({"public_key": CLIENT_KEY, "proof": PROOF, "name": "x".repeat(65)}).to_string(),
            json!({"public_key": CLIENT_KEY, "proof": PROOF, "admin": true}).to_string(),
        ] {
            assert_eq!(answer(&t.0, &decode(SERVER).unwrap(), body.as_bytes()).0, 400, "{body}");
        }
        assert!(t.0.pending().is_some(), "the secret is not spent");
    }

    #[test]
    fn addresses() {
        assert_eq!(split_address("mac.local:8104").unwrap(), ("mac.local".into(), 8104));
        assert_eq!(split_address("[fe80::1]:1").unwrap(), ("[fe80::1]".into(), 1));
        for bad in ["mac.local", "mac:0", "mac:65536", "fe80::1:80", ":80", "a b:80", "a/b:80", "[x]y:80"] {
            assert!(split_address(bad).is_err(), "{bad}");
        }
        assert_eq!(host_part("::1").unwrap(), "[::1]");
    }
}
