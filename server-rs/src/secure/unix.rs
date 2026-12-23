//! The Unix socket of secure mode (docs/secure-channel.md, Same Mac): in a private folder, for our own user only, and
//! never made by removing something that is not ours.

use super::store::{lock_file, private_dir};
use std::io::{Read, Seek, Write};
use std::os::fd::RawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

/// sockaddr_un's sun_path, with its final zero
const MAX_PATH: usize = 104;

/// A listening socket. Its file is removed when this is dropped, if it is still the one made here.
pub struct Socket {
    pub listener: UnixListener,
    path: PathBuf,
    id: (u64, u64),
    /// PATH.lock: one server per path, and which socket it made
    _lock: std::fs::File,
}

fn id_of(path: &Path) -> Option<(u64, u64)> {
    std::fs::symlink_metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

impl Socket {
    pub fn bind(path: &str) -> Result<Socket, String> {
        let path = PathBuf::from(path);
        let shown = path.display().to_string();
        if shown.len() >= MAX_PATH {
            return Err(format!("--unix {shown}: longer than {} bytes, the system's limit", MAX_PATH - 1));
        }
        let dir = match path.parent() {
            Some(d) if path.file_name().is_some() && !d.as_os_str().is_empty() => d,
            _ => return Err(format!("--unix {shown}: give a path in a folder of its own")),
        };
        private_dir(dir)?;
        let lock = PathBuf::from(format!("{shown}.lock"));
        let lock = lock_file(&lock, false)?.ok_or_else(|| format!("{shown}: another eryth server is using it"))?;
        let mut made = String::new();
        (&lock).take(100).read_to_string(&mut made).map_err(|e| format!("{shown}.lock: {e}"))?;
        clear_stale(&path, &made)?;
        let listener = UnixListener::bind(&path).map_err(|e| format!("cannot listen on {shown}: {e}"))?;
        // until here only the folder keeps others out
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(|e| format!("{shown}: {e}"))?;
        let m = std::fs::symlink_metadata(&path).map_err(|e| format!("{shown}: {e}"))?;
        let s = Socket { listener, id: (m.dev(), m.ino()), path, _lock: lock };
        if !m.file_type().is_socket() || m.mode() & 0o777 != 0o600 || m.uid() != unsafe { libc::geteuid() } {
            return Err(format!("{shown}: is not the private socket just made"));
        }
        let mut f = &s._lock;
        f.set_len(0)
            .and_then(|_| f.rewind())
            .and_then(|_| f.write_all(format!("{} {}\n", s.id.0, s.id.1).as_bytes()))
            .map_err(|e| format!("{shown}.lock: {e}"))?;
        Ok(s)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        if id_of(&self.path) == Some(self.id) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Remove the socket a server that crashed left at `path`: one this lock file says it made (`made`), and that nobody
/// answers on. Anything else there stays, and is an error.
fn clear_stale(path: &Path, made: &str) -> Result<(), String> {
    let m = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        m => m.map_err(|e| format!("{}: {e}", path.display()))?,
    };
    let keep = |why: &str| Err(format!("{}: {why}; choose another path, or remove it yourself", path.display()));
    if !m.file_type().is_socket() {
        return keep("exists and is not a socket");
    }
    if made.trim() != format!("{} {}", m.dev(), m.ino()) {
        return keep("a socket that no eryth server is known to have made");
    }
    match UnixStream::connect(path) {
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {}
        _ => return keep("a socket that is in use"),
    }
    std::fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The user at the other end of a connected socket.
pub fn peer_uid(fd: RawFd) -> Option<u32> {
    let (mut uid, mut gid) = (0, 0);
    (unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } == 0).then_some(uid)
}

/// Whether a connection is let in: only our own user is, not even root.
pub fn admits(me: u32, peer: Option<u32>) -> bool {
    peer == Some(me)
}

#[cfg(test)]
mod tests {
    use super::super::store::tests::temp;
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn only_our_own_user_is_let_in() {
        assert!(admits(501, Some(501)));
        for peer in [Some(502), Some(0), None] {
            assert!(!admits(501, peer), "{peer:?}");
        }
        let (a, _b) = UnixStream::pair().unwrap();
        assert_eq!(peer_uid(a.as_raw_fd()), Some(unsafe { libc::geteuid() }));
        assert_eq!(peer_uid(-1), None);
    }

    #[test]
    fn made_private_and_removed_after() {
        let t = temp();
        let p = t.0.dir.join("run/e.sock");
        let s = Socket::bind(p.to_str().unwrap()).unwrap();
        let mode = |p: &Path| std::fs::symlink_metadata(p).unwrap().mode() & 0o777;
        assert_eq!((mode(&p), mode(p.parent().unwrap()), mode(&t.0.dir.join("run/e.sock.lock"))), (0o600, 0o700, 0o600));
        assert!(Socket::bind(p.to_str().unwrap()).err().unwrap().contains("another eryth server"));
        drop(s);
        assert!(!p.exists());
    }

    #[test]
    fn a_folder_open_to_others_is_refused_and_left_alone() {
        let t = temp();
        let d = t.0.dir.join("open");
        std::fs::create_dir(&d).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Socket::bind(d.join("e.sock").to_str().unwrap()).is_err());
        assert_eq!(std::fs::metadata(&d).unwrap().mode() & 0o777, 0o755);
    }

    #[test]
    fn replaces_only_its_own_dead_socket() {
        let t = temp();
        let p = t.0.dir.join("e.sock");
        let path = p.to_str().unwrap();
        // left by a crash: recorded in the lock file, nobody listening
        let s = Socket::bind(path).unwrap();
        let (id, lock) = (s.id, s._lock.try_clone().unwrap());
        drop(s.listener.try_clone().unwrap());
        std::mem::forget(s); // the listener's descriptor stays open: still in use
        drop(lock);
        assert_eq!(id_of(&p), Some(id));
        assert!(clear_stale(&p, &format!("{} {}\n", id.0, id.1)).unwrap_err().contains("in use"));
        // a socket of somebody else, dead
        std::fs::remove_file(&p).unwrap();
        drop(UnixListener::bind(&p).unwrap());
        assert!(clear_stale(&p, "1 2\n").unwrap_err().contains("known to have made"));
        assert!(clear_stale(&p, "").is_err() && p.exists());
        let m = std::fs::symlink_metadata(&p).unwrap();
        clear_stale(&p, &format!("{} {}\n", m.dev(), m.ino())).unwrap();
        assert!(!p.exists());
        // a file
        std::fs::write(&p, "mine").unwrap();
        assert!(clear_stale(&p, "").unwrap_err().contains("not a socket"));
        assert_eq!(std::fs::read(&p).unwrap(), b"mine");
    }
}
