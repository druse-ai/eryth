# Secure channel

`eryth server` can take chats over a channel that nobody between the client and the server can read:

- `--unix PATH`, for a client on the same Mac: a Unix domain socket that only your user account can open.
- `--tls`, for a client on another Mac: TLS 1.3 that ends inside the eryth process, with both sides' keys pinned.

Either flag, or both together, puts the server in **secure mode**. Without them it serves plain HTTP
([server.md](server.md)) and nothing here applies.

## What it protects, and what it does not

Protected:

- **The network path (`--tls`).** A router, proxy, tunnel or other machine on the way sees ciphertext. It cannot pose
  as the server, whose key the client pins, or as a client, whose key the server lists. The key exchange is
  X25519MLKEM768 when the client offers it (Node.js 26 does), so a recording made today stays closed to a later
  quantum computer; other clients get X25519 or P-256.
- **Other user accounts on the Mac (`--unix`).** The folder, the socket and the kernel's peer check keep them out.
- **One paired client from another.** Each has its own prompt cache, and cannot reuse, time or purge another's.

Not protected:

- **The Mac that runs eryth holds the plaintext in memory while it computes.** Whoever controls that Mac (root) or
  the account eryth runs under can read the chats. The same is true of the client's Mac and account.
- Programs of the same user from each other: with `--unix` they are one client.
- Traffic analysis. An observer of the network sees when chats happen, the size of each request, the length of each
  reply and the pace of tokens. Streamed events are padded to multiples of 512 bytes, so token lengths do not show.
- A client can tell when others use the server: requests run one at a time in the order they came, and many or long
  ones delay the rest. With `--tls` a client gets at most half of the connections, the queue and the memory for request
  bodies (503 beyond), so it cannot shut the others out.

## Server options

| option | meaning |
|---|---|
| `--unix PATH` | listen on this Unix socket; opens no TCP port unless `--tls` is given too |
| `--tls` | TLS on `--host`/`--port` instead of plain HTTP |
| `--secure-dir DIR` | keys and paired clients (default `~/.eryth/secure`) |
| `--purge-idle S` | purge a client's prompt cache after S seconds without a request (default 900, 0 = never) |

A secure server never serves plain HTTP: `--unix` with `--host` or `--port` but no `--tls` is refused. So are
`--engine-log`, `--stats-log` and `--test-hooks`, because they write down or reveal what was said, or when;
`--engine-args` options other than the engine's speed settings, for the same reason; and an engine whose `info` does
not say `"purge": true`. Speech models (Breeze TTS) have no secure mode. `/report` answers 404. Error replies go to the
client that caused them; the log gets their status code only, and otherwise holds counts, speeds and times.

## Files

`--secure-dir` is a folder with mode 0700, owned by the user, holding files with mode 0600. The server and the
commands create it, and refuse to run when the folder or a file has another owner, wider permissions, an access control
list that lets anybody else in, is a link, or is on a volume that ignores owners (disk images usually do).

| file | content |
|---|---|
| `identity.pem` | the server's P-256 private key and self-signed certificate, made on first use |
| `clients.json` | paired clients: fingerprint, name, time added |
| `pairing.json` | the pending pairing, if any: secret and expiry |
| `server.json` | the running server's address, for `eryth pair` |

Deleting `identity.pem` gives the server a new key: every client must be paired again. A `clients.json` that cannot be
read or parsed lets nobody in.

## Same Mac: `--unix PATH`

```
eryth server --model DIR --unix ~/.eryth/run/eryth.sock
```

The server makes the socket's folder with mode 0700, or accepts an existing one by the rules for `--secure-dir`;
it never changes an existing folder. The socket has mode 0600, and the server closes a connection whose peer
(`getpeereid`) is not its own user, root included. `PATH.lock` beside it is held while the server runs and records
which socket it made. A socket left by a crash or a power cut is replaced if it is the recorded one and nobody answers
on it; anything else at PATH stops the server.

A client checks before it connects: `lstat` of the folder and the socket, both owned by its own uid with no group or
other permission bits, the first a directory and the second a socket. Then it speaks plain HTTP/1.1, without pairing.

```js
const own = (p, kind) => {
  const s = fs.lstatSync(p);
  if (!s[kind]() || s.uid !== process.getuid() || (s.mode & 0o077)) throw new Error(`${p}: not private`);
};
own(path.dirname(sock), 'isDirectory'); own(sock, 'isSocket');
http.request({ socketPath: sock, method: 'POST', path: '/v1/chat/completions', headers: { 'Content-Type': 'application/json' } });
```

## Other Mac: `--tls`

```
eryth server --model DIR --tls --host 0.0.0.0 --port 8104     # on the Mac that runs eryth
eryth pair                                                    # there, once per client: prints a pairing string
eryth clients                                                 # the server's fingerprint and the paired clients
eryth clients revoke FINGERPRINT|NAME
```

**Fingerprint** always means the SHA-256 of a public key, the server's or a client's, in DER SubjectPublicKeyInfo form,
as base64url without padding (43 characters).

### Pairing string

```
eryth-pair:1:<host>:<port>:<server fingerprint>:<secret>
```

- `host`: an IPv4 address, a DNS name, or an IPv6 address in square brackets. `port`: 1 to 65535.
- `secret`: 18 random bytes (144 bits) as base64url, 24 characters.
- A client first removes all white space (terminals wrap long lines), then requires a match with
  `^eryth-pair:1:(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+):([0-9]{1,5}):([A-Za-z0-9_-]{43}):([A-Za-z0-9_-]{24})$`, and that
  decoding and re-encoding the last two fields gives the same text.

The secret works once and for 10 minutes. `eryth pair` again replaces it, `eryth pair --cancel` withdraws it, `--name
NAME` sets the client's name. The address is the running server's, with this Mac's first network address when it
listens on all of them; `--address HOST:PORT` gives another one. Treat the string as a password while it is valid:
whoever uses it first is paired. If your client is refused, look at `eryth clients` and revoke what is not yours.

### What a client does

A client uses Node.js's `crypto`, `tls` and `https` only. To pair, once per server:

1. Parse the pairing string.
2. Make a P-256 key pair: `crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' })`. Export the public key as DER SPKI
   (91 bytes). Never send the private key anywhere.
3. Open a TLS connection to `host:port` with `minVersion: 'TLSv1.3'`, `servername: 'eryth'` and
   `rejectUnauthorized: false`, and no client certificate. This is the only connection made without a pinned key, so:
4. On `secureConnect`, **before writing anything**, take `socket.getPeerX509Certificate()` and compare the fingerprint
   of its `publicKey` with the one in the string. On a mismatch destroy the socket, and tell the user that this is not
   the server that made the string. Keep the certificate (`toString()`, PEM) from that same call: Node.js 18 and 22
   hand it out only once per connection.
5. Send `POST /v1/pair` on that same socket, with JSON:
   - `public_key`: the client's SPKI in base64.
   - `proof`: base64url of HMAC-SHA256, keyed with the 18 secret bytes, over the ASCII text
     `eryth-pair-1\n<server fingerprint>\n<client fingerprint>\n`. The server fingerprint is that of the certificate
     received in step 4.
   - `name`: optional label, up to 64 printable ASCII characters; `eryth pair --name` wins over it.
6. A 200 reply is `{"fingerprint", "name", "certificate"}`: the client's own fingerprint, and a certificate (PEM) for
   its public key, which TLS libraries want next to a key. 403 means a wrong, used or expired secret, without saying
   which; 400 a malformed request. Errors have the form `{"error": {"code", "message", "type"}}`. The server closes the
   connection after its reply.
7. Save the address, the server certificate, the client certificate and the client private key. The key belongs in the
   system's secret store, or in a file with mode 0600.

From then on every connection uses both certificates:

```js
const fingerprint = (key) => crypto.createHash('sha256').update(key.export({ type: 'spki', format: 'der' })).digest('base64url');
const agent = new https.Agent({
  keepAlive: true, maxCachedSessions: 0, minVersion: 'TLSv1.3', servername: 'eryth',
  ca: serverCertificatePem, cert: clientCertificatePem, key: clientPrivateKeyPem,
  checkServerIdentity: (_host, c) => fingerprint(new crypto.X509Certificate(c.raw).publicKey) === serverFingerprint
    ? undefined : new Error('eryth: the server key changed'),
});
https.request({ agent, host, port, method: 'POST', path: '/v1/chat/completions', headers: { 'Content-Type': 'application/json' } });
```

With `ca` only the saved server certificate is accepted, and `checkServerIdentity` checks its key once more. Leave
`rejectUnauthorized` at its default (true). Never offer the user a way past a changed server key other than pairing
again. The server closes a kept-alive connection that is idle for `--keep-alive` seconds, and a client's connections
after a purge: when a reused socket (`req.reusedSocket`) fails with `ECONNRESET`, send the request once more.
`server/tests/secure_client.mjs` is a complete client.

What a refusal looks like. In TLS 1.3 the client finishes its handshake before the server has judged its certificate,
so a refusal arrives as an error on the first read or write (`code` as Node.js 26 names it):

| what the client sees | meaning |
|---|---|
| `DEPTH_ZERO_SELF_SIGNED_CERT`, or the error from `checkServerIdentity` | not the paired server: stop |
| `ERR_SSL_TLSV1_ALERT_ACCESS_DENIED` | this client's key is not paired, or was revoked |
| `ERR_SSL_TLSV13_ALERT_CERTIFICATE_REQUIRED`, when pairing | no pairing is pending: the string was used, withdrawn or expired |
| `ECONNRESET`, or an end in the middle of a reply | the connection was cut: revoked, the server stopped, or one of the two alerts was lost |
| 404 from `POST /v1/cache/purge` | the server is not in secure mode |

### Wire details

- TLS 1.3 only, ALPN `http/1.1`, HTTP/1.1 inside with the same endpoints as [server.md](server.md). No session
  tickets, resumption or early data: every connection proves both keys, so a revoke cannot be outlived.
- Keys are P-256 (ECDSA with SHA-256). The certificates are only containers for them: the server ignores names,
  dates and issuer, and any X.509 v3 certificate that holds a paired key works.
- Without a pending pairing, a client without a listed key fails the handshake. While one is pending, a client with no
  certificate is let in for one request, `POST /v1/pair`, of at most 4 KB; anything else gets 403.
- The handshake must finish within 10 seconds. Of more than 256 unfinished ones, the oldest from the address (IPv6: the
  /64 network) with the most gives way.
- Revoking works on open connections too: within a second the server closes them, which stops their requests. The
  client's cache is purged when the request that the server is working on ends, ahead of all that wait.
- `reasoning_effort` works with every model: `none`, `minimal`, `low`, `medium`, `high` and `xhigh` are accepted, and
  one a model does not have becomes its nearest. Any other value gets a 400 that names the model's levels.
- `GET /props` also has `purge_idle`, the server's `--purge-idle` in seconds (0 = never).
- A streamed event is followed by an SSE comment line (starting with `:`), which readers of server-sent events skip.

## Purging the prompt cache

The prompt cache lives in memory only. `POST /v1/cache/purge` (any body; secure mode only) waits its turn behind the
requests that came before it, removes everything the server keeps of the calling client, and answers when that is done:

```json
{"purged": true, "snapshots": 3, "tokens": 48211}
```

The numbers count what was removed. The same happens without a call after `--purge-idle` seconds and on a revoke, ahead
of waiting requests, and for all clients on SIGINT, SIGTERM or SIGHUP. Closing a request's connection stops it, so a
client that wants all of it gone closes its requests first.

A purge waits for the engine's current step, at most one decoding step or one chunk of the prompt (4,096 tokens on M5
and later, 2,048 before) with its images, and then takes 10 to 15 ms per GB of engine buffers (M5 Max). A server told to
stop closes every connection, purges and exits; it gives up after 20 seconds, or on a second signal. If it is killed
(SIGKILL) before that, the engine sees its pipe close, stops at the same points, purges and exits. What the server
held is then not overwritten, and its socket, `PATH.lock` and `server.json` stay until the next start.

Overwritten with zeros, then freed:

- in the engine: the client's snapshots and, if it was the last to run, the live state: KV cache, recurrent state,
  logits, token history, drafter state, and the buffers of prefill, decode and image encoding;
- in the server: its token ids, message text and decoded images. The tokenizer's word cache is not used.

In secure mode every block of memory that the server's Rust code or the engine's C++ code frees is overwritten first,
purge or not, and core dumps are off. When another client's request comes in between, the live state is overwritten
before that request starts.

If the engine does not confirm a purge, the server ends the engine process and starts a new one. macOS clears a dead
process's memory before another process gets it. `tools/purge_check.sh` searches a running engine for what a purge left.

Not guaranteed to be overwritten: CPU registers and stacks; memory inside macOS frameworks, the Metal driver and C
libraries; pipe and socket buffers in the kernel; pages that macOS compressed or wrote to its (encrypted) swap file or
sleep image; and, after a crash or a SIGKILL, what that process held, until macOS reuses the memory.

## Test vectors

The private keys are the SHA-256 of the ASCII texts `eryth test vector: server` and `eryth test vector: client`, taken
as P-256 scalars. The secret is the bytes 0 to 17.

```
server public key (SPKI, base64)
  MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEgKHqgbSbdmbQ9FCgFRAP7oEh64GqDTxEYZE60W6WFV0MNUjIT4p8YtQGvED8IJYKe2xXVM0DuOoo5ula91UByg==
server fingerprint
  fkesM3nn-gPNR9bWooinxS4CAjjxDymaxwbF7RnyRWY
client public key (SPKI, base64)
  MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEFQN/wQMsF+pNugTbFfBcBcMHzueoycIUETOWaRvjFJu5tH8gaTkZfGFxOC54rJhF6yrmESL+1NF8WlLynRETeg==
client fingerprint
  oYrcZjv-NPtqtAlpLaMPTMtcCxqDYiabys5_DKW1og4
pairing string
  eryth-pair:1:192.0.2.7:8443:fkesM3nn-gPNR9bWooinxS4CAjjxDymaxwbF7RnyRWY:AAECAwQFBgcICQoLDA0ODxAR
proof
  zunawbVtHI1ZUj0BC73zpPoqx3iwaARsxmUvrwbqqHM
```

Strings to refuse: another version (`eryth-pair:2:…`), port 0 or 65536, a missing field, a 42-character fingerprint,
and the fingerprint above ending in `Z` instead of `Y` (its unused last bits are not zero).
