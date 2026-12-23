// A client of eryth's secure mode with Node.js's own modules only: the steps of docs/secure-channel.md as code.
//
//   node secure_client.mjs pair PAIRING_STRING FILE [NAME]   pair with a server, save what later connections need
//   node secure_client.mjs chat FILE|SOCKET TEXT             one streamed chat, over TLS or a Unix socket
//   node secure_client.mjs purge FILE|SOCKET                 purge this client's prompt cache
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import path from 'node:path';
import tls from 'node:tls';
import { pathToFileURL } from 'node:url';

export const fingerprint = (publicKey) =>
  crypto.createHash('sha256').update(publicKey.export({ type: 'spki', format: 'der' })).digest('base64url');

const PAIRING =
  /^eryth-pair:1:(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+):([0-9]{1,5}):([A-Za-z0-9_-]{43}):([A-Za-z0-9_-]{24})$/;

/** Step 1. */
export function parsePairing(text) {
  const m = PAIRING.exec(text.replace(/\s+/g, ''));
  const canonical = (s) => Buffer.from(s, 'base64url').toString('base64url') === s;
  if (!m || +m[2] < 1 || +m[2] > 65535 || !canonical(m[3]) || !canonical(m[4])) throw new Error('not a pairing string');
  return { host: m[1].replace(/^\[|\]$/g, ''), port: +m[2], server: m[3], secret: Buffer.from(m[4], 'base64url') };
}

export const proof = (secret, server, client) =>
  crypto.createHmac('sha256', secret).update(`eryth-pair-1\n${server}\n${client}\n`).digest('base64url');

/** Steps 2 to 7: resolves to what the later connections need. */
export async function pair(text, name) {
  const p = parsePairing(text);
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' });
  const socket = tls.connect({
    host: p.host, port: p.port, servername: 'eryth', minVersion: 'TLSv1.3', rejectUnauthorized: false,
  });
  await new Promise((ok, no) => socket.once('secureConnect', ok).once('error', no));
  // nothing has been written yet, and nothing is unless this is the server that made the string
  const certificate = socket.getPeerX509Certificate();
  if (fingerprint(certificate.publicKey) !== p.server) {
    socket.destroy();
    throw new Error('this is not the server that made the pairing string');
  }
  const body = JSON.stringify({
    public_key: publicKey.export({ type: 'spki', format: 'der' }).toString('base64'),
    proof: proof(p.secret, p.server, fingerprint(publicKey)),
    name,
  });
  const r = await send({ createConnection: () => socket, method: 'POST', path: '/v1/pair' }, body, http);
  if (r.status !== 200) throw new Error(`pairing refused (${r.status}): ${r.text}`);
  return {
    host: p.host, port: p.port, server: p.server, ca: certificate.toString(),
    cert: JSON.parse(r.text).certificate, key: privateKey.export({ type: 'pkcs8', format: 'pem' }),
  };
}

/** How to reach a paired server (what pair() resolved to), or a Unix socket (its path). */
export function connection(to) {
  if (typeof to === 'string') {
    const own = (p, kind) => {
      const s = fs.lstatSync(p);
      if (!s[kind]() || s.uid !== process.getuid() || s.mode & 0o077) throw new Error(`${p}: not private`);
    };
    own(path.dirname(to), 'isDirectory');
    own(to, 'isSocket');
    return { via: http, options: { socketPath: to } };
  }
  const agent = new https.Agent({
    keepAlive: true, maxCachedSessions: 0, minVersion: 'TLSv1.3', servername: 'eryth',
    ca: to.ca, cert: to.cert, key: to.key,
    checkServerIdentity: (_host, c) =>
      fingerprint(new crypto.X509Certificate(c.raw).publicKey) === to.server
        ? undefined : new Error('eryth: the server key changed'),
  });
  return { via: https, options: { agent, host: to.host, port: to.port } };
}

function send(options, body, via, onData) {
  return new Promise((ok, no) => {
    const headers = body === undefined ? {} : { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) };
    const req = via.request({ ...options, headers }, (res) => {
      let text = '';
      res.setEncoding('utf8');
      res.on('data', (d) => { text += d; onData?.(d); });
      res.on('end', () => ok({ status: res.statusCode, text }));
      res.on('error', no); // the connection closed inside the reply: a revoke looks like this
    });
    req.on('error', no);
    req.end(body);
  });
}

export function request(to, method, where, body) {
  const { via, options } = connection(to);
  return send({ ...options, method, path: where }, body === undefined ? undefined : JSON.stringify(body), via)
    .finally(() => options.agent?.destroy());
}

/** A streamed chat: calls onText with each piece, resolves to the last event (finish reason, timings). */
export async function chat(to, messages, onText, more = {}) {
  const { via, options } = connection(to);
  let rest = '', last = null, done = false;
  const read = (d) => {
    const lines = (rest + d).split('\n');
    rest = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue; // blank lines and comments (padding)
      if (line === 'data: [DONE]') { done = true; continue; }
      const event = JSON.parse(line.slice(6));
      if (event.error) throw new Error(event.error.message);
      onText(event.choices[0]?.delta ?? {});
      last = event;
    }
  };
  const body = JSON.stringify({ messages, stream: true, ...more });
  const r = await send({ ...options, method: 'POST', path: '/v1/chat/completions' }, body, via, read)
    .finally(() => options.agent?.destroy());
  if (r.status !== 200 || !done) throw new Error(`chat failed (${r.status}): ${done ? '' : 'cut off '}${r.text.slice(0, 300)}`);
  return last;
}

async function main([what, where, ...args]) {
  if (what === 'pair') {
    const [file, name] = args;
    fs.writeFileSync(file, JSON.stringify(await pair(where, name)), { mode: 0o600 });
    console.log(JSON.stringify({ paired: true }));
    return;
  }
  const to = fs.lstatSync(where).isSocket() ? where : JSON.parse(fs.readFileSync(where));
  if (what === 'chat') {
    let content = '';
    const last = await chat(to, [{ role: 'user', content: args[0] }], (d) => { content += d.content ?? ''; });
    console.log(JSON.stringify({ content, finish: last.choices[0].finish_reason, timings: last.timings }));
  } else if (what === 'purge') {
    const r = await request(to, 'POST', '/v1/cache/purge', {});
    console.log(JSON.stringify({ status: r.status, ...JSON.parse(r.text) }));
  } else {
    throw new Error(`unknown command ${what}`);
  }
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  main(process.argv.slice(2)).catch((e) => {
    console.error(e.code ? `${e.code}: ${e.message}` : e.message);
    process.exit(1);
  });
}
