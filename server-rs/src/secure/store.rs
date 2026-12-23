//! The files of secure mode (docs/secure-channel.md, Files): the server's identity, the paired clients, the pending
//! pairing and the running server's address. Every one is refused when somebody else could have read or written it.

use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer};
use serde::{Deserialize, Serialize};
use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use super::acl;

/// A file here is at most this long
const MAX_FILE: u64 = 1 << 20;

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    unsafe { libc::arc4random_buf(b.as_mut_ptr().cast(), N) };
    b
}

/// The SHA-256 of a public key (DER SubjectPublicKeyInfo): how keys are named everywhere.
pub fn fingerprint(spki: &[u8]) -> [u8; 32] {
    let d = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, spki);
    d.as_ref().try_into().expect("a SHA-256 is 32 bytes")
}

pub fn encode(b: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(b)
}

/// base64url without padding of exactly N bytes, in its one canonical form.
pub fn decode<const N: usize>(s: &str) -> Option<[u8; N]> {
    let v: [u8; N] = URL_SAFE_NO_PAD.decode(s).ok()?.try_into().ok()?;
    (encode(&v) == s).then_some(v)
}

/// The folder and everything in it: ours, closed to others, and what it says it is (not a link).
fn check_private(m: &std::fs::Metadata, what: &Path, dir: bool) -> Result<(), String> {
    let what = what.display();
    if dir && !m.is_dir() || !dir && !m.is_file() {
        return Err(format!("{what}: not a {}", if dir { "folder" } else { "plain file" }));
    }
    private_to(unsafe { libc::geteuid() }, m.uid(), m.mode()).map_err(|e| format!("{what}: {e}"))
}

/// Whether something with this owner and mode is private to user `me`.
pub fn private_to(me: u32, owner: u32, mode: u32) -> Result<(), String> {
    if owner != me {
        return Err(format!("belongs to user {owner}, not to you ({me})"));
    }
    if mode & 0o077 != 0 {
        return Err(format!("other users have access (mode {:03o}); take it away with chmod go=", mode & 0o777));
    }
    Ok(())
}

/// Err for a place on a volume mounted without owners, as macOS does with disk images and external disks: every account
/// then counts as the owner of every file on it, and the mode keeps nobody out.
fn check_volume(at: &Path) -> Result<(), String> {
    let e = |e: std::io::Error| format!("{}: {e}", at.display());
    let p = std::ffi::CString::new(at.as_os_str().as_encoded_bytes()).map_err(|_| e(ErrorKind::InvalidInput.into()))?;
    let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(p.as_ptr(), &mut fs) } != 0 {
        return Err(e(std::io::Error::last_os_error()));
    }
    if fs.f_flags & libc::MNT_IGNORE_OWNERSHIP as u32 != 0 {
        return Err(format!(
            "{}: its volume ignores who owns a file, so every account on this Mac could read what is private; use a \
             folder on another volume",
            at.display()
        ));
    }
    Ok(())
}

/// Make a folder with mode 0700 and without the access control list that it inherits, its missing parents too.
fn make_dir(dir: &Path) -> std::io::Result<()> {
    let make = || std::fs::DirBuilder::new().mode(0o700).create(dir);
    let made = match (make(), dir.parent()) {
        (Err(e), Some(up)) if e.kind() == ErrorKind::NotFound && !up.as_os_str().is_empty() => {
            make_dir(up)?;
            make()
        }
        (r, _) => r,
    };
    match made {
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(()), // by somebody else, a moment ago: checked by the caller
        r => r.and_then(|_| acl::clear(dir)),
    }
}

/// Make a private folder, or accept one that is private already.
pub fn private_dir(dir: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(dir) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let there = dir.ancestors().find(|p| p.exists()).unwrap_or(Path::new("."));
            check_volume(there)?;
            make_dir(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
        }
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    }
    check_volume(dir)?;
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    check_private(&m, dir, true)?;
    acl::check(acl::Of::Path(dir)).map_err(|e| format!("{}: {e}", dir.display()))
}

/// The same for a file that is open, by what is open.
fn check_file(f: &std::fs::File, path: &Path) -> Result<(), String> {
    check_private(&f.metadata().map_err(|e| format!("{}: {e}", path.display()))?, path, false)?;
    acl::check(acl::Of::File(f)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Open a private file for reading and writing, made if missing, and hold its lock until it is dropped.
/// `wait`: false gives Ok(None) when another process holds it.
pub fn lock_file(path: &Path, wait: bool) -> Result<Option<std::fs::File>, String> {
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(e)?;
    check_file(&f, path)?;
    let how = libc::LOCK_EX | if wait { 0 } else { libc::LOCK_NB };
    if unsafe { libc::flock(f.as_raw_fd(), how) } != 0 {
        let err = std::io::Error::last_os_error();
        return if err.raw_os_error() == Some(libc::EWOULDBLOCK) { Ok(None) } else { Err(e(err)) };
    }
    Ok(Some(f))
}

/// The server's key pair and the certificate that carries it.
pub struct Identity {
    pub key: PrivatePkcs8KeyDer<'static>,
    pub cert: CertificateDer<'static>,
    pub fingerprint: [u8; 32],
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Paired {
    pub fingerprint: String,
    pub name: String,
    /// Unix time
    pub added: u64,
}

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ClientsFile {
    version: u32,
    clients: Vec<Paired>,
}

/// pairing.json
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub version: u32,
    pub secret: String,
    pub created: u64,
    pub expires: u64,
    pub name: Option<String>,
}

/// server.json
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Running {
    pub version: u32,
    pub pid: i32,
    pub host: String,
    pub port: u16,
}

pub struct Store {
    pub dir: PathBuf,
}

fn pem(label: &str, der: &[u8]) -> String {
    let b = STANDARD.encode(der);
    let lines: Vec<&str> = (0..b.len()).step_by(64).map(|i| &b[i..b.len().min(i + 64)]).collect();
    format!("-----BEGIN {label}-----\n{}\n-----END {label}-----\n", lines.join("\n"))
}

pub fn cert_pem(der: &[u8]) -> String {
    pem("CERTIFICATE", der)
}

impl Store {
    /// --secure-dir, or ~/.eryth/secure: made if missing.
    pub fn open(dir: Option<&str>) -> Result<Store, String> {
        let dir = match dir {
            Some(d) => PathBuf::from(d),
            None => {
                let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).ok_or("HOME is not set; give --secure-dir")?;
                PathBuf::from(home).join(".eryth/secure")
            }
        };
        private_dir(&dir)?;
        Ok(Store { dir })
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        let path = self.dir.join(name);
        let e = |e: std::io::Error| format!("{}: {e}", path.display());
        let flags = libc::O_NOFOLLOW | libc::O_NONBLOCK;
        let f = match std::fs::OpenOptions::new().read(true).custom_flags(flags).open(&path) {
            Err(x) if x.kind() == ErrorKind::NotFound => return Ok(None),
            f => f.map_err(e)?,
        };
        check_file(&f, &path)?;
        let mut v = vec![];
        f.take(MAX_FILE + 1).read_to_end(&mut v).map_err(e)?;
        if v.len() as u64 > MAX_FILE {
            return Err(format!("{}: too large", path.display()));
        }
        Ok(Some(v))
    }

    fn json<T: for<'a> Deserialize<'a>>(&self, name: &str) -> Result<Option<T>, String> {
        let Some(b) = self.read(name)? else { return Ok(None) };
        let bad = |e: serde_json::Error| format!("{}: line {}: malformed", self.dir.join(name).display(), e.line());
        serde_json::from_slice(&b).map(Some).map_err(bad)
    }

    /// Replace a file whole: a reader sees the old one or the new one.
    fn write(&self, name: &str, data: &[u8]) -> Result<(), String> {
        let path = self.dir.join(name);
        let tmp = self.dir.join(format!(".{name}.{}", encode(&random::<9>())));
        let r = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .and_then(|mut f| f.write_all(data).and_then(|_| f.sync_all()))
            .and_then(|_| std::fs::rename(&tmp, &path));
        r.map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })
    }

    fn write_json(&self, name: &str, v: &impl Serialize) -> Result<(), String> {
        let mut b = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
        b.push(b'\n');
        self.write(name, &b)
    }

    fn remove(&self, name: &str) -> Result<bool, String> {
        match std::fs::remove_file(self.dir.join(name)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
            Err(e) => Err(format!("{}: {e}", self.dir.join(name).display())),
        }
    }

    /// Held around every read-change-write of the files.
    fn lock(&self) -> Result<std::fs::File, String> {
        lock_file(&self.dir.join("lock"), true)?.ok_or_else(|| "lock: held".into())
    }

    /// The server's identity, made on first use.
    pub fn identity(&self) -> Result<Identity, String> {
        let _lock = self.lock()?;
        const NAME: &str = "identity.pem";
        if self.read(NAME)?.is_none() {
            let (key, cert) = super::tls::new_identity()?;
            self.write(NAME, (pem("PRIVATE KEY", &key) + &cert_pem(&cert)).as_bytes())?;
        }
        let b = self.read(NAME)?.ok_or("identity.pem: gone")?;
        let bad = |e| format!("{}: {e}", self.dir.join(NAME).display());
        let key = PrivatePkcs8KeyDer::from_pem_slice(&b).map_err(bad)?;
        let cert = CertificateDer::from_pem_slice(&b).map_err(bad)?;
        let spki = super::tls::public_key(&cert).ok_or_else(|| format!("{}: bad certificate", self.dir.join(NAME).display()))?;
        Ok(Identity { fingerprint: fingerprint(&spki), key, cert })
    }

    pub fn clients(&self) -> Result<Vec<Paired>, String> {
        let f: ClientsFile = self.json("clients.json")?.unwrap_or(ClientsFile { version: 1, clients: vec![] });
        if f.version != 1 || f.clients.iter().any(|c| decode::<32>(&c.fingerprint).is_none()) {
            return Err(format!("{}: malformed", self.dir.join("clients.json").display()));
        }
        Ok(f.clients)
    }

    fn save_clients(&self, clients: Vec<Paired>) -> Result<(), String> {
        self.write_json("clients.json", &ClientsFile { version: 1, clients })
    }

    /// Remove the client with this fingerprint or, if just one has it, this name.
    pub fn revoke(&self, which: &str) -> Result<Paired, String> {
        let _lock = self.lock()?;
        let mut all = self.clients()?;
        let hits: Vec<usize> = match all.iter().position(|c| c.fingerprint == which) {
            Some(i) => vec![i],
            None => (0..all.len()).filter(|&i| all[i].name == which).collect(),
        };
        match hits[..] {
            [i] => {
                let c = all.remove(i);
                self.save_clients(all)?;
                Ok(c)
            }
            [] => Err(format!("no paired client {which:?}")),
            _ => Err(format!("{} clients are named {which:?}: give the fingerprint", hits.len())),
        }
    }

    pub fn start_pairing(&self, p: &Pending) -> Result<(), String> {
        let _lock = self.lock()?;
        self.write_json("pairing.json", p)
    }

    pub fn cancel_pairing(&self) -> Result<bool, String> {
        let _lock = self.lock()?;
        self.remove("pairing.json")
    }

    /// The pending pairing, if it has not run out. A clock set back does not make one last longer.
    pub fn pending(&self) -> Option<Pending> {
        let t = now();
        let p: Pending = self.json("pairing.json").ok()??;
        (p.version == 1 && p.created <= t && t < p.expires && p.expires - p.created <= super::pairing::LIFE).then_some(p)
    }

    /// Pair a client if `proves` accepts the pending secret. The secret is gone before the client is added, so it
    /// cannot work twice. Err(None): refused; Err(Some): the files cannot be written.
    pub fn pair(
        &self,
        key: &[u8; 32],
        name: Option<&str>,
        proves: impl Fn(&Pending) -> bool,
    ) -> Result<Paired, Option<String>> {
        let _lock = self.lock().map_err(Some)?;
        let p = self.pending().filter(|p| proves(p)).ok_or(None)?;
        if !self.remove("pairing.json").map_err(Some)? {
            return Err(None);
        }
        let name = p.name.as_deref().or(name).unwrap_or("client").to_string();
        let c = Paired { fingerprint: encode(key), name, added: now() };
        let mut all = self.clients().map_err(Some)?;
        all.retain(|x| x.fingerprint != c.fingerprint);
        all.push(c.clone());
        self.save_clients(all).map_err(Some)?;
        Ok(c)
    }

    pub fn set_running(&self, host: &str, port: u16) -> Result<(), String> {
        let r = Running { version: 1, pid: std::process::id() as i32, host: host.into(), port };
        self.write_json("server.json", &r)
    }

    /// The running server, if there is one.
    pub fn running(&self) -> Option<Running> {
        let r: Running = self.json("server.json").ok()??;
        (r.version == 1 && r.pid > 0 && unsafe { libc::kill(r.pid, 0) } == 0).then_some(r)
    }

    pub fn clear_running(&self) {
        if self.running().is_some_and(|r| r.pid == std::process::id() as i32) {
            let _ = self.remove("server.json");
        }
    }

    /// Changes whenever clients.json is replaced, edited or removed.
    fn stamp(&self) -> Option<Stamp> {
        let m = std::fs::symlink_metadata(self.dir.join("clients.json")).ok()?;
        Some((m.ino(), m.size(), m.ctime(), m.ctime_nsec(), m.mode(), m.uid()))
    }
}

/// inode, size, change time, mode and owner of clients.json
type Stamp = (u64, u64, i64, i64, u32, u32);

/// The keys in clients.json, read again when the file changes. A file that cannot be used allows nobody.
#[derive(Clone)]
pub struct Allowed {
    pub store: Arc<Store>,
    kept: Arc<Mutex<Kept>>,
}

#[derive(Default)]
struct Kept {
    stamp: Option<Stamp>,
    keys: Vec<[u8; 32]>,
    /// why the file could not be used the last time, as logged
    said: Option<String>,
}

impl Kept {
    /// The file with this stamp, read now. A failed read is not kept: the reason may lie outside the file (no file
    /// descriptors left) and pass without a change to it.
    fn renew(&mut self, stamp: Stamp, read: Result<Vec<Paired>, String>) {
        *self = match read {
            Ok(c) => {
                Kept { stamp: Some(stamp), keys: c.iter().filter_map(|c| decode(&c.fingerprint)).collect(), said: None }
            }
            Err(e) => {
                if self.said.as_ref() != Some(&e) {
                    crate::server::log(&format!("no client is let in: {e}"));
                }
                Kept { said: Some(e), ..Default::default() }
            }
        };
    }
}

impl std::fmt::Debug for Allowed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Allowed")
    }
}

impl Allowed {
    pub fn new(store: Arc<Store>) -> Allowed {
        Allowed { store, kept: Default::default() }
    }

    pub fn has(&self, key: &[u8; 32]) -> bool {
        let mut k = self.kept.lock().unwrap();
        // the stamp is taken before the file is read: a change in between is seen at the next call
        match self.store.stamp() {
            None => *k = Kept::default(),
            Some(s) if k.stamp != Some(s) => k.renew(s, self.store.clients()),
            _ => {}
        }
        k.keys.contains(key)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// A store in a folder of its own, removed when dropped.
    pub struct Temp(pub Arc<Store>);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.dir);
        }
    }
    pub fn temp() -> Temp {
        let d = std::env::temp_dir().join(format!("eryth-test-{}", encode(&random::<9>())));
        Temp(Arc::new(Store::open(d.to_str()).unwrap()))
    }
    pub fn pending(created: u64, expires: u64) -> Pending {
        Pending { version: 1, secret: encode(&[7; 18]), created, expires, name: None }
    }

    #[test]
    fn a_failed_read_of_the_clients_is_tried_again() {
        let t = temp();
        t.0.save_clients(vec![Paired { fingerprint: encode(&[5; 32]), name: "a".into(), added: 1 }]).unwrap();
        let a = Allowed::new(t.0.clone());
        let stamp = t.0.stamp().unwrap();
        a.kept.lock().unwrap().renew(stamp, Err("Too many open files".into()));
        assert!(a.kept.lock().unwrap().keys.is_empty());
        assert!(a.has(&[5; 32]), "the file has not changed since");
        assert!(!a.has(&[6; 32]));
    }

    #[test]
    fn an_acl_for_others_is_refused() {
        let t = temp();
        let chmod = |how: &[&str], p: &Path| assert!(std::process::Command::new("chmod").args(how).arg(p).status().unwrap().success());
        let clients = t.0.dir.join("clients.json");
        t.0.save_clients(vec![Paired { fingerprint: encode(&[5; 32]), name: "a".into(), added: 1 }]).unwrap();
        let a = Allowed::new(t.0.clone());
        assert!(a.has(&[5; 32]));
        let me = String::from_utf8(std::process::Command::new("id").arg("-un").output().unwrap().stdout).unwrap();
        for p in [&clients, &t.0.dir] {
            chmod(&["+a", "everyone deny delete"], p); // as macOS puts on the folders of a home
            chmod(&["+a", &format!("user:{} allow read,write", me.trim())], p);
            assert!(a.has(&[5; 32]) && Store::open(t.0.dir.to_str()).is_ok(), "{p:?}");
            chmod(&["+a", "everyone allow read,write"], p);
            if p == &clients {
                assert!(!a.has(&[5; 32]));
                assert!(t.0.clients().unwrap_err().contains("chmod -N"));
            } else {
                assert!(Store::open(t.0.dir.to_str()).err().unwrap().contains("chmod -N"));
            }
            chmod(&["-N"], p);
            assert!(a.has(&[5; 32]) && Store::open(t.0.dir.to_str()).is_ok(), "{p:?}");
        }
        // a new folder does not take over the list of the one it is made in
        let open = t.0.dir.join("open");
        std::fs::create_dir(&open).unwrap();
        // whether it lets others in or keeps this user from replacing the files, which means deleting them
        for list in ["allow list,search,add_file", "deny delete"] {
            chmod(&["-N"], &open);
            chmod(&["+a", &format!("everyone {list},file_inherit,directory_inherit")], &open);
            let keys = open.join(&list[..4]).join("eryth/keys");
            let made = Store::open(keys.to_str()).unwrap();
            for _ in 0..2 {
                made.save_clients(vec![]).unwrap();
            }
            assert_eq!(made.clients().unwrap().len(), 0);
            for p in [&keys, keys.parent().unwrap(), keys.parent().unwrap().parent().unwrap()] {
                let out = std::process::Command::new("ls").args(["-lde"]).arg(p).output().unwrap().stdout;
                assert_eq!(String::from_utf8(out).unwrap().lines().count(), 1, "{p:?} has no list");
            }
        }
    }

    #[test]
    fn owner_and_mode() {
        assert!(private_to(501, 501, 0o100600).is_ok() && private_to(501, 501, 0o40700).is_ok());
        for (owner, mode) in [(502, 0o600), (0, 0o600), (501, 0o640), (501, 0o604), (501, 0o610), (501, 0o601)] {
            assert!(private_to(501, owner, mode).is_err(), "{owner} {mode:o}");
        }
    }

    #[test]
    fn open_or_linked_files_are_refused() {
        let t = temp();
        let s = &t.0;
        s.save_clients(vec![]).unwrap();
        let p = s.dir.join("clients.json");
        assert_eq!(std::fs::metadata(&p).unwrap().mode() & 0o777, 0o600);
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(s.clients().unwrap_err().contains("mode 644"));
        std::fs::rename(&p, s.dir.join("other")).unwrap();
        std::os::unix::fs::symlink("other", &p).unwrap();
        assert!(s.clients().is_err(), "a link");
        std::fs::set_permissions(&s.dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Store::open(s.dir.to_str()).is_err(), "an open folder");
    }

    #[test]
    fn the_identity_stays() {
        let t = temp();
        let a = t.0.identity().unwrap();
        let b = t.0.identity().unwrap();
        assert_eq!((a.fingerprint, &a.cert), (b.fingerprint, &b.cert));
    }

    #[test]
    fn allowed_follows_the_file_and_fails_closed() {
        let t = temp();
        let a = Allowed::new(t.0.clone());
        let key = [3; 32];
        assert!(!a.has(&key), "no file");
        t.0.start_pairing(&pending(now(), now() + 60)).unwrap();
        t.0.pair(&key, Some("one"), |_| true).unwrap();
        assert!(a.has(&key) && !a.has(&[4; 32]));
        std::fs::write(t.0.dir.join("clients.json"), "{\"version\": 1, \"clients\": [").unwrap();
        assert!(!a.has(&key), "malformed");
        t.0.save_clients(vec![Paired { fingerprint: encode(&key), name: "one".into(), added: 1 }]).unwrap();
        assert!(a.has(&key));
        t.0.revoke("one").unwrap();
        assert!(!a.has(&key), "revoked");
    }

    #[test]
    fn revoke_by_name_must_be_clear() {
        let t = temp();
        let c = |k: u8, name: &str| Paired { fingerprint: encode(&[k; 32]), name: name.into(), added: 1 };
        t.0.save_clients(vec![c(1, "mac"), c(2, "mac"), c(3, "phone")]).unwrap();
        assert!(t.0.revoke("mac").unwrap_err().contains("fingerprint"));
        assert!(t.0.revoke("tablet").is_err());
        assert_eq!(t.0.revoke(&encode(&[1; 32])).unwrap(), c(1, "mac"));
        assert_eq!(t.0.revoke("mac").unwrap(), c(2, "mac"));
        assert_eq!(t.0.clients().unwrap(), [c(3, "phone")]);
    }

    #[test]
    fn a_secret_works_once_and_in_time() {
        let t = temp();
        let (s, t0) = (&t.0, now());
        assert_eq!(s.pair(&[1; 32], None, |_| true).unwrap_err(), None, "none pending");
        s.start_pairing(&pending(t0, t0 + 60)).unwrap();
        assert_eq!(s.pair(&[1; 32], None, |_| false).unwrap_err(), None, "wrong secret");
        assert_eq!(s.pair(&[1; 32], None, |_| true).unwrap().name, "client");
        assert_eq!(s.pair(&[2; 32], None, |_| true).unwrap_err(), None, "used");
        for (from, to) in [(t0 - 700, t0 - 100), (t0 - 60, t0), (t0 + 100, t0 + 200), (t0 - 10, t0 + 9000)] {
            s.start_pairing(&pending(from, to)).unwrap();
            assert_eq!(s.pair(&[2; 32], None, |_| true).unwrap_err(), None, "{from}..{to} at {t0}");
        }
        assert_eq!(s.clients().unwrap().len(), 1);
    }

    #[test]
    fn base64url_is_canonical() {
        let f = "fkesM3nn-gPNR9bWooinxS4CAjjxDymaxwbF7RnyRWY";
        assert_eq!(encode(&decode::<32>(f).unwrap()), f);
        for bad in ["fkesM3nn-gPNR9bWooinxS4CAjjxDymaxwbF7RnyRWZ", &f[1..], &format!("{f}="), ""] {
            assert!(decode::<32>(bad).is_none(), "{bad}");
        }
    }
}
