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
use tokio::sync::{watch, Semaphore};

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
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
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
    /// None: `who` has `max` of them already.
    pub fn add(self: &Arc<Conns>, who: Client, max: usize) -> Option<Conn> {
        let (tx, close) = watch::channel(Close::No);
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut open = self.open.lock().unwrap();
        if open.values().filter(|(c, _)| *c == who).count() >= max {
            return None;
        }
        open.insert(id, (who, tx));
        Some(Conn { id, list: self.clone(), close })
    }

    /// Tell the connections `which` picks to close. One that was told to close now is not told less.
    pub fn close(&self, how: Close, which: impl Fn(&Client) -> bool) {
        for (_, tx) in self.open.lock().unwrap().values().filter(|(who, _)| which(who)) {
            tx.send_if_modified(|c| {
                let more = how > *c;
                if more {
                    *c = how;
                }
                more
            });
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
    /// requests waiting in the queue
    queued: Mutex<HashMap<Client, usize>>,
    /// room for the bodies of a client's requests, where it is limited
    bodies: Mutex<HashMap<Client, Arc<Semaphore>>>,
}

impl Secure {
    pub fn new(allowed: Option<store::Allowed>, purge_idle: f64) -> Secure {
        Secure {
            conns: Default::default(),
            allowed,
            purge_idle: (purge_idle > 0.0).then(|| Duration::from_secs_f64(purge_idle)),
            seen: Default::default(),
            named: Default::default(),
            queued: Default::default(),
            bodies: Default::default(),
        }
    }

    /// How much of `all` one client may take: half where there can be others, so that none shuts the others out.
    pub fn share(&self, all: usize) -> usize {
        if self.allowed.is_some() { all.div_ceil(2) } else { all }
    }

    /// The budget for bodies of `who`'s requests, of `all` bytes for everybody.
    pub fn body_budget(&self, who: Client, all: usize) -> Arc<Semaphore> {
        let mut b = self.bodies.lock().unwrap();
        b.entry(who).or_insert_with(|| crate::body::budget(self.share(all))).clone()
    }

    /// A place in the queue for a request of `who`; false: it has its share of `max` places already.
    pub fn enter_queue(&self, who: Client, max: usize) -> bool {
        let mut q = self.queued.lock().unwrap();
        let n = q.entry(who).or_default();
        let ok = *n < self.share(max);
        *n += ok as usize;
        ok
    }

    pub fn leave_queue(&self, who: Client) {
        if let Some(n) = self.queued.lock().unwrap().get_mut(&who) {
            *n = n.saturating_sub(1);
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

    /// A request of `who` has arrived. Refused or not, its connection holds the text.
    pub fn heard(&self, who: Client) {
        let mut seen = self.seen.lock().unwrap();
        let idle = seen.entry(who).or_insert(Some(Instant::now()));
        if idle.is_some() {
            *idle = Some(Instant::now());
        }
    }

    /// `who`'s state is gone (None: everybody's).
    pub fn purged(&self, who: Option<Client>) {
        let gone = |c: &Client| who.is_none() || who == Some(*c);
        self.seen.lock().unwrap().retain(|c, _| !gone(c));
        self.named.lock().unwrap().retain(|c| !gone(c));
    }

    /// Look for clients to purge: revoked ones, whose connections this closes, and those idle for --purge-idle. True if
    /// there is one more than last time: it stays on the list `to_purge` until the worker has purged it.
    pub fn due(&self) -> bool {
        let mut out: HashSet<Client> = self.conns.clients().into_iter().collect();
        let mut named = self.named.lock().unwrap();
        let seen = self.seen.lock().unwrap();
        out.extend(seen.keys());
        out.retain(|c| !self.allows(c));
        if !out.is_empty() {
            self.conns.close(Close::Now, |c| out.contains(c));
        }
        if let Some(limit) = self.purge_idle {
            let queued = self.queued.lock().unwrap();
            let waits = |c: &Client| queued.get(c).is_some_and(|n| *n > 0);
            let idle = seen.iter().filter(|(c, idle)| idle.is_some_and(|t| t.elapsed() >= limit) && !waits(c));
            out.extend(idle.map(|(c, _)| *c));
        }
        let before = named.len();
        named.extend(out);
        named.len() > before
    }

    pub fn to_purge(&self) -> Vec<Client> {
        self.named.lock().unwrap().iter().copied().collect()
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
        let wait = || std::thread::sleep(Duration::from_millis(5));
        s.working(Client::Local, true);
        s.heard(Client::Local);
        wait();
        assert!(!s.due(), "a request runs");
        s.working(Client::Local, false);
        assert!(s.enter_queue(Client::Local, 1));
        wait();
        assert!(!s.due(), "a request waits");
        s.leave_queue(Client::Local);
        assert!(s.due());
        assert!(!s.due(), "already named");
        assert_eq!(s.to_purge(), [Client::Local]);
        s.purged(Some(Client::Local));
        assert!(s.to_purge().is_empty() && !s.due());
        s.heard(Client::Local); // a request that never reached the worker
        wait();
        assert!(s.due());
        let never = Secure::new(None, 0.0);
        never.working(Client::Local, false);
        wait();
        assert!(!never.due(), "--purge-idle 0");
    }

    #[test]
    fn an_unlisted_client_is_due_and_its_connections_close() {
        let s = Secure::new(None, 0.0); // no list: nobody with a key is allowed
        let revoked = Client::Key([1; 32]);
        let (gone, kept) = (s.conns.add(revoked, 9).unwrap(), s.conns.add(Client::Local, 9).unwrap());
        assert!(s.due());
        assert!(!s.due(), "already named");
        assert_eq!(s.to_purge(), [revoked]);
        s.purged(Some(revoked));
        s.conns.close(Close::AfterReply, |c| *c == revoked);
        assert_eq!((*gone.close.borrow(), *kept.close.borrow()), (Close::Now, Close::No));
        drop(gone);
        assert!(!s.due());
        s.working(revoked, false); // no connection, but state that is still held
        assert!(s.due());
        s.purged(Some(revoked));
        assert!(!s.due());
    }

    #[test]
    fn a_client_has_its_share_only() {
        let t = store::tests::temp();
        let s = Secure::new(Some(store::Allowed::new(t.0.clone())), 0.0);
        let (a, b) = (Client::Key([1; 32]), Client::Key([2; 32]));
        assert_eq!([s.share(1), s.share(5), s.share(64)], [1, 3, 32]);
        assert_eq!([a, a, a, b].map(|c| s.enter_queue(c, 4)), [true, true, false, true]);
        s.leave_queue(a);
        assert!(s.enter_queue(a, 4));
        let held: Vec<_> = (0..3).map(|_| s.conns.add(a, 2)).collect();
        assert_eq!(held.iter().flatten().count(), 2);
        assert!(s.conns.add(b, 2).is_some());
        drop(held);
        assert!(s.conns.add(a, 2).is_some());
        let own = |c| s.body_budget(c, 4 << 20).available_permits();
        let _some = s.body_budget(a, 4 << 20).try_acquire_many_owned(20).unwrap();
        assert_eq!((own(a), own(b)), (12, 32), "in steps of 64 KB, half of them each");
        assert_eq!(Secure::new(None, 0.0).share(64), 64, "the only client");
    }

    #[test]
    fn paths_are_cut_to_names() {
        let v = serde_json::json!({"dflash": "/Users/someone/models/d2/", "kv_bits": 16, "l": ["/a/b", "c/d"]});
        assert_eq!(without_paths(&v), serde_json::json!({"dflash": "d2", "kv_bits": 16, "l": ["b", "c/d"]}));
    }
}
