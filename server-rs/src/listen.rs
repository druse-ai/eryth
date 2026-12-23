//! The listeners of `eryth server`, and what a connection goes through before its requests are handled: plain HTTP, or
//! in secure mode a Unix socket and TLS (docs/secure-channel.md).
use super::*;
use crate::secure::{pairing, store, tls::Tls, unix, Close, Secure};
use std::collections::VecDeque;
use std::net::IpAddr;
use std::os::fd::AsRawFd;
use tokio::signal::unix::{signal, Signal, SignalKind};
use tokio::sync::OwnedSemaphorePermit;
use tokio::task::AbortHandle;
use tokio::time::timeout;

/// a TLS handshake, or a pairing, must be over in this time
const HANDSHAKE: Duration = Duration::from_secs(10);
/// TLS connections that have not shown a paired key yet: beyond this the oldest is closed
const MAX_UNFINISHED: usize = 64;
/// how often revoked and idle clients are looked for
const TICK: Duration = Duration::from_millis(500);
/// a stopping server waits this long for the purge
const LAST_PURGE: Duration = Duration::from_secs(20);

pub(super) struct Listeners {
    plain: Option<std::net::TcpListener>,
    unix: Option<unix::Socket>,
    tls: Option<(std::net::TcpListener, Tls, Arc<store::Store>, [u8; 32])>,
}

/// Plain HTTP on an address other computers can reach: say so.
pub(crate) fn warn_if_open(listener: &std::net::TcpListener) {
    let Ok(a) = listener.local_addr() else { return };
    let loopback = match a.ip() {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(v6.is_loopback(), |v4| v4.is_loopback()),
        ip => ip.is_loopback(),
    };
    if !loopback {
        eprintln!(
            "eryth server: WARNING: plain HTTP on {a}: anyone on the network can read the chats and use the model. \
             --tls encrypts them and lets only paired clients in (docs/secure-channel.md)"
        );
    }
}

impl Listeners {
    pub(super) fn bind(a: &Args) -> Result<(Listeners, Option<Secure>), String> {
        let tcp = || {
            std::net::TcpListener::bind((a.host.as_str(), a.port))
                .map_err(|e| format!("cannot listen on {}:{}: {e}", a.host, a.port))
        };
        if !a.secure() {
            let l = tcp()?;
            warn_if_open(&l);
            return Ok((Listeners { plain: Some(l), unix: None, tls: None }, None));
        }
        let unix = a.unix.as_deref().map(unix::Socket::bind).transpose()?;
        let mut allowed = None;
        let tls = if a.tls {
            let store = Arc::new(store::Store::open(a.secure_dir.as_deref())?);
            let id = store.identity()?;
            store.clients()?; // unreadable: say so now, not by refusing everybody
            let list = store::Allowed::new(store.clone());
            let tls = Tls::new(&id, list.clone())?;
            let l = tcp()?;
            store.set_running(&a.host, l.local_addr().map_err(|e| e.to_string())?.port())?;
            allowed = Some(list);
            Some((l, tls, store, id.fingerprint))
        } else {
            None
        };
        Ok((Listeners { plain: None, unix, tls }, Some(Secure::new(allowed, a.purge_idle))))
    }

    /// Where the server listens, for the log.
    pub(super) fn places(&self, a: &Args) -> String {
        let unix = a.unix.as_ref().map(|p| format!("unix:{p}"));
        let tls = self.tls.as_ref().map(|(l, _, _, key)| {
            let port = l.local_addr().map_or(a.port, |x| x.port());
            format!("tls://{}:{port} (key {})", a.host, store::encode(key))
        });
        let plain = self.plain.as_ref().map(|_| format!("http://{}:{}", a.host, a.port));
        [unix, tls, plain].into_iter().flatten().collect::<Vec<_>>().join(" and ")
    }
}

impl Drop for Listeners {
    fn drop(&mut self) {
        if let Some((_, _, store, _)) = &self.tls {
            store.clear_running();
        }
    }
}

/// Waits forever without a listener.
async fn accept(l: &Option<tokio::net::TcpListener>) -> std::io::Result<tokio::net::TcpStream> {
    match l {
        Some(l) => l.accept().await.map(|(s, _)| s),
        None => std::future::pending().await,
    }
}

async fn accept_unix(l: &Option<tokio::net::UnixListener>) -> std::io::Result<tokio::net::UnixStream> {
    match l {
        Some(l) => l.accept().await.map(|(s, _)| s),
        None => std::future::pending().await,
    }
}

async fn hangup(s: &mut Option<Signal>) {
    match s {
        Some(s) => drop(s.recv().await),
        None => std::future::pending().await,
    }
}

const BUSY: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";

/// Accept connections until SIGINT or SIGTERM.
pub(super) async fn run(mut l: Listeners, http: Arc<Http>, max_connections: usize) {
    fn nonblocking(l: std::net::TcpListener) -> tokio::net::TcpListener {
        l.set_nonblocking(true).expect("nonblocking listener");
        tokio::net::TcpListener::from_std(l).expect("tokio listener")
    }
    let plain = l.plain.take().map(nonblocking);
    let unix = l.unix.as_ref().map(|s| {
        let l = s.listener.try_clone().expect("the Unix socket");
        l.set_nonblocking(true).expect("nonblocking listener");
        tokio::net::UnixListener::from_std(l).expect("tokio listener")
    });
    let tls = l.tls.as_ref().map(|(l, ..)| nonblocking(l.try_clone().expect("the TLS port")));
    let slots = Arc::new(Semaphore::new(max_connections));
    let unfinished = Arc::new(Unfinished::default());
    let secure = http.shared.secure.is_some();
    let mut tick = tokio::time::interval(TICK);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut sigint = signal(SignalKind::interrupt()).unwrap();
    let mut sigterm = signal(SignalKind::terminate()).unwrap();
    // a closed terminal ends a secure server the orderly way too
    let mut sighup = secure.then(|| signal(SignalKind::hangup()).unwrap());
    // e.g. out of file descriptors: the connection stays pending, so don't spin
    let pause = || tokio::time::sleep(Duration::from_millis(50));
    loop {
        tokio::select! {
            r = accept(&plain) => {
                let Ok(stream) = r else { pause().await; continue };
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    let _ = stream.try_write(BUSY);
                    continue;
                };
                let stream = StallGuard { io: stream, limit: http.timeout, timer: None };
                tokio::spawn(serve(stream, Client::Plain, http.clone(), slot));
            }
            r = accept_unix(&unix) => {
                let Ok(stream) = r else { pause().await; continue };
                if !unix::admits(unsafe { libc::geteuid() }, unix::peer_uid(stream.as_raw_fd())) {
                    status("refused a connection of another user on the Unix socket");
                    continue;
                }
                let Ok(slot) = slots.clone().try_acquire_owned() else {
                    let _ = stream.try_write(BUSY);
                    continue;
                };
                let stream = StallGuard { io: stream, limit: http.timeout, timer: None };
                tokio::spawn(serve(stream, Client::Local, http.clone(), slot));
            }
            r = accept(&tls) => {
                let Ok(stream) = r else { pause().await; continue };
                let _ = stream.set_nodelay(true);
                let (_, tls, store, key) = l.tls.as_ref().expect("a TLS connection has a TLS listener");
                let stream = StallGuard { io: stream, limit: http.timeout, timer: None };
                let hello = tokio_rustls::TlsAcceptor::from(tls.config()).accept(stream);
                let entry = unfinished.enter();
                let id = entry.id;
                let task = handshake(hello, entry, http.clone(), slots.clone(), store.clone(), *key);
                unfinished.started(id, tokio::spawn(task).abort_handle());
            }
            _ = tick.tick(), if secure => {
                for who in http.shared.secure.iter().flat_map(|s| s.due()) {
                    let _ = http.jobs.send(Job::Purge { who: Some(who), done: None });
                }
            }
            _ = sigint.recv() => break,
            _ = sigterm.recv() => break,
            _ = hangup(&mut sighup) => break,
        }
    }
    let Some(s) = &http.shared.secure else { return };
    // stop every request, then overwrite what is left; another signal ends the wait
    s.conns.close(Close::Now, |_| true);
    if !http.shared.status.lock().unwrap().ready {
        return;
    }
    let (tx, rx) = oneshot::channel();
    let _ = http.jobs.send(Job::Purge { who: None, done: Some(tx) });
    tokio::select! {
        r = timeout(LAST_PURGE, rx) => match r {
            Ok(Ok(_)) => log("prompt cache purged"),
            _ => log("the purge did not finish; ending the engine"),
        },
        _ = sigint.recv() => {}
        _ = sigterm.recv() => {}
    }
}

/// TLS connections before they have shown a paired key.
#[derive(Default)]
struct Unfinished {
    list: Mutex<(u64, VecDeque<(u64, Option<AbortHandle>)>)>,
}

/// One of them; leaves the list when dropped.
struct Entry {
    id: u64,
    all: Arc<Unfinished>,
}

impl Unfinished {
    /// Add a connection; the oldest makes room.
    fn enter(self: &Arc<Unfinished>) -> Entry {
        let mut l = self.list.lock().unwrap();
        l.0 += 1;
        let id = l.0;
        let oldest = if l.1.len() >= MAX_UNFINISHED { l.1.pop_front() } else { None };
        l.1.push_back((id, None));
        drop(l);
        if let Some((_, Some(task))) = oldest {
            task.abort();
        }
        Entry { id, all: self.clone() }
    }

    fn started(&self, id: u64, task: AbortHandle) {
        if let Some(e) = self.list.lock().unwrap().1.iter_mut().find(|(i, _)| *i == id) {
            e.1 = Some(task);
        }
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        self.all.list.lock().unwrap().1.retain(|(i, _)| *i != self.id);
    }
}

/// A TLS connection from its first byte: a paired client goes on to `serve`, one without a certificate (let in only
/// while a pairing is pending) to `pair`.
async fn handshake(
    hello: tokio_rustls::Accept<StallGuard<tokio::net::TcpStream>>,
    entry: Entry,
    http: Arc<Http>,
    slots: Arc<Semaphore>,
    store: Arc<store::Store>,
    server_key: [u8; 32],
) {
    let Ok(Ok(mut stream)) = timeout(HANDSHAKE, hello).await else { return };
    let cert = stream.get_ref().1.peer_certificates().and_then(|c| c.first());
    let Some(cert) = cert else {
        let _ = timeout(HANDSHAKE, pair(stream, store, server_key)).await;
        return;
    };
    let Some(key) = crate::secure::tls::public_key(cert) else { return };
    let who = Client::Key(store::fingerprint(&key));
    drop(entry);
    let Ok(slot) = slots.try_acquire_owned() else {
        use tokio::io::AsyncWriteExt as _;
        let _ = stream.write_all(BUSY).await;
        let _ = stream.shutdown().await;
        return;
    };
    serve(stream, who, http, slot).await;
}

/// The one request of a client that is not paired yet: POST /v1/pair.
async fn pair(stream: impl AsyncRead + AsyncWrite + Unpin, store: Arc<store::Store>, server_key: [u8; 32]) {
    let svc = hyper::service::service_fn(move |req: Request<Incoming>| {
        let store = store.clone();
        async move {
            let refused = ReqErr { code: 403, message: "pair first".into(), etype: "permission_error" };
            if req.method() != Method::POST || req.uri().path() != "/v1/pair" {
                return Ok::<_, Infallible>(send_error(&refused));
            }
            let Ok(body) = http_body_util::Limited::new(req.into_body(), pairing::MAX_REQUEST).collect().await else {
                return Ok(send_error(&ReqErr::bad("the request is too large or was cut off")));
            };
            let body = body.to_bytes();
            let r = tokio::task::spawn_blocking(move || pairing::answer(&store, &server_key, &body)).await;
            let Ok((code, v, paired)) = r else { return Ok(send_error(&ReqErr::internal("pairing failed"))) };
            match paired {
                Some(c) => log(&format!("paired {} ({})", c.fingerprint, c.name)),
                None => log(&format!("a pairing was refused ({code})")),
            }
            Ok(send_json(code, &v))
        }
    });
    let _ = hyper::server::conn::http1::Builder::new()
        .keep_alive(false)
        .serve_connection(hyper_util::rt::TokioIo::new(stream), svc)
        .await;
}

/// The requests of one connection. In secure mode it ends when its client is revoked or purged.
async fn serve(stream: impl AsyncRead + AsyncWrite + Unpin, who: Client, http: Arc<Http>, _slot: OwnedSemaphorePermit) {
    let shared = http.shared.clone();
    // on the list first, checked second: a revoke in between finds it there
    let mut entry = shared.secure.as_ref().map(|s| s.conns.add(who));
    if shared.secure.as_ref().is_some_and(|s| !s.allows(&who)) {
        return;
    }
    let idle = http.keep_alive;
    let svc = hyper::service::service_fn(move |req| {
        let http = http.clone();
        async move { Ok::<_, Infallible>(http.handle(req, who).await) }
    });
    let conn = hyper::server::conn::http1::Builder::new()
        .timer(hyper_util::rt::TokioTimer::new())
        // hyper's header timer also runs while a kept-alive connection waits for its next request
        .header_read_timeout(idle)
        .serve_connection(hyper_util::rt::TokioIo::new(stream), svc);
    tokio::pin!(conn);
    loop {
        let close = async {
            if let Some(e) = &mut entry {
                if e.close.changed().await.is_ok() {
                    return *e.close.borrow();
                }
            }
            std::future::pending().await
        };
        tokio::select! {
            _ = conn.as_mut() => return,
            how = close => match how {
                Close::No => {}
                Close::AfterReply => conn.as_mut().graceful_shutdown(),
                Close::Now => return, // drops the request, which cancels it
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_unfinished_connection_makes_room() {
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        rt.block_on(async {
            let all = Arc::new(Unfinished::default());
            let tasks: Vec<_> = (0..MAX_UNFINISHED + 2)
                .map(|_| {
                    let e = all.enter();
                    let id = e.id;
                    let t = tokio::spawn(async move {
                        let _e = e;
                        std::future::pending::<()>().await
                    });
                    all.started(id, t.abort_handle());
                    t
                })
                .collect();
            tokio::task::yield_now().await;
            let ended: Vec<bool> = tasks.iter().map(|t| t.is_finished()).collect();
            assert_eq!(ended.iter().filter(|e| **e).count(), 2);
            assert!(ended[0] && ended[1]);
            assert_eq!(all.list.lock().unwrap().1.len(), MAX_UNFINISHED);
        });
    }
}
