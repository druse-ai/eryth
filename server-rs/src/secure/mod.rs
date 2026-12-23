//! Secure mode (docs/secure-channel.md): who a connection belongs to, the paired clients, open connections by client,
//! and when a client's prompt cache is due to be purged.

pub mod acl;
pub mod cli;
pub mod pairing;
pub mod store;
pub mod tls;
pub mod unix;
pub mod wipe;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;

/// Whose requests a connection carries. Each client has its own prompt cache.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Client {
    /// plain HTTP: every connection is the same client
    Plain,
    /// the Unix socket: every process of our own user
    Local,
    /// TLS: the fingerprint of the paired key
    Key([u8; 32]),
}

/// What a connection should do: carry on, close after the reply in progress, or close now.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Close {
    No,
    AfterReply,
    Now,
}

/// The open connections of a secure server, by client.
#[derive(Default)]
pub struct Conns {
    next: AtomicU64,
    open: Mutex<HashMap<u64, (Client, watch::Sender<Close>)>>,
}

/// One open connection; leaves the list when dropped.
pub struct Conn {
    id: u64,
    list: Arc<Conns>,
    pub close: watch::Receiver<Close>,
}

impl Drop for Conn {
    fn drop(&mut self) {
        self.list.open.lock().unwrap().remove(&self.id);
    }
}

impl Conns {
    pub fn add(self: &Arc<Conns>, who: Client) -> Conn {
        let (tx, close) = watch::channel(Close::No);
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.open.lock().unwrap().insert(id, (who, tx));
        Conn { id, list: self.clone(), close }
    }

    /// Tell the connections `which` picks to close.
    pub fn close(&self, how: Close, which: impl Fn(&Client) -> bool) {
        for (who, tx) in self.open.lock().unwrap().values() {
            if which(who) {
                let _ = tx.send(how);
            }
        }
    }

    fn clients(&self) -> Vec<Client> {
        self.open.lock().unwrap().values().map(|(c, _)| *c).collect()
    }
}

/// What a secure server shares between its connections and its worker.
pub struct Secure {
    pub conns: Arc<Conns>,
    /// the paired clients (--tls)
    pub allowed: Option<store::Allowed>,
    /// --purge-idle
    pub purge_idle: Option<Duration>,
    /// clients the server may hold something of: since when idle, or None while a request of theirs runs
    seen: Mutex<HashMap<Client, Option<Instant>>>,
    /// clients due() has named and the worker has not purged yet
    named: Mutex<HashSet<Client>>,
}

impl Secure {
    pub fn new(allowed: Option<store::Allowed>, purge_idle: f64) -> Secure {
        Secure {
            conns: Default::default(),
            allowed,
            purge_idle: (purge_idle > 0.0).then(|| Duration::from_secs_f64(purge_idle)),
            seen: Default::default(),
            named: Default::default(),
        }
    }

    /// Whether `who` may still use the server.
    pub fn allows(&self, who: &Client) -> bool {
        match (who, &self.allowed) {
            (Client::Local, _) => true,
            (Client::Key(k), Some(a)) => a.has(k),
            _ => false,
        }
    }

    /// The worker starts (true) or has finished (false) a request of `who`.
    pub fn working(&self, who: Client, on: bool) {
        self.seen.lock().unwrap().insert(who, (!on).then(Instant::now));
    }

    /// `who`'s state is gone (None: everybody's).
    pub fn purged(&self, who: Option<Client>) {
        let gone = |c: &Client| who.is_none() || who == Some(*c);
        self.seen.lock().unwrap().retain(|c, _| !gone(c));
        self.named.lock().unwrap().retain(|c| !gone(c));
    }

    /// The clients to purge now: revoked ones, whose connections this closes, and those idle for --purge-idle. A
    /// client is named once until the worker has purged it.
    pub fn due(&self) -> Vec<Client> {
        let mut out: HashSet<Client> = self.conns.clients().into_iter().collect();
        let mut named = self.named.lock().unwrap();
        let seen = self.seen.lock().unwrap();
        out.extend(seen.keys());
        out.retain(|c| !self.allows(c));
        if !out.is_empty() {
            self.conns.close(Close::Now, |c| out.contains(c));
        }
        if let Some(limit) = self.purge_idle {
            out.extend(seen.iter().filter(|(_, idle)| idle.is_some_and(|t| t.elapsed() >= limit)).map(|(c, _)| *c));
        }
        out.into_iter().filter(|c| named.insert(*c)).collect()
    }
}

/// Settings and file names a secure server may show to a client: paths cut to their last part, since the rest names
/// folders and accounts of this Mac.
pub fn without_paths(v: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match v {
        Value::String(s) if s.starts_with('/') => {
            Value::String(s.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_string())
        }
        Value::Array(a) => Value::Array(a.iter().map(without_paths).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), without_paths(v))).collect()),
        v => v.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_clients_are_due_once_and_working_ones_never() {
        let s = Secure::new(None, 0.001);
        s.working(Client::Local, true);
        std::thread::sleep(Duration::from_millis(5));
        assert!(s.due().is_empty(), "a request runs");
        s.working(Client::Local, false);
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(s.due(), [Client::Local]);
        assert!(s.due().is_empty(), "already named");
        let never = Secure::new(None, 0.0);
        never.working(Client::Local, false);
        std::thread::sleep(Duration::from_millis(5));
        assert!(never.due().is_empty(), "--purge-idle 0");
    }

    #[test]
    fn an_unlisted_client_is_due_and_its_connections_close() {
        let s = Secure::new(None, 0.0); // no list: nobody with a key is allowed
        let (gone, kept) = (s.conns.add(Client::Key([1; 32])), s.conns.add(Client::Local));
        assert_eq!(s.due(), [Client::Key([1; 32])]);
        assert!(s.due().is_empty(), "already named");
        s.purged(Some(Client::Key([1; 32])));
        assert_eq!((*gone.close.borrow(), *kept.close.borrow()), (Close::Now, Close::No));
        drop(gone);
        assert!(s.due().is_empty());
        s.working(Client::Key([1; 32]), false); // no connection, but state that is still held
        assert_eq!(s.due(), [Client::Key([1; 32])]);
        s.purged(Some(Client::Key([1; 32])));
        assert!(s.due().is_empty());
    }

    #[test]
    fn paths_are_cut_to_names() {
        let v = serde_json::json!({"dflash": "/Users/someone/models/d2/", "kv_bits": 16, "l": ["/a/b", "c/d"]});
        assert_eq!(without_paths(&v), serde_json::json!({"dflash": "d2", "kv_bits": 16, "l": ["b", "c/d"]}));
    }
}
