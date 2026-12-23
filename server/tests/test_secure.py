"""Secure mode (docs/secure-channel.md) against mock_engine.py: the Unix socket, TLS with pinned keys, pairing and
revoking, one prompt cache per client, purging, and that nothing of a chat reaches a log. The client here is Python's
ssl module; secure_client.mjs is the documented Node.js one."""
import base64
import contextlib
import hashlib
import hmac
import http.client
import json
import os
import re
import resource
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path

from util import MODEL_DIR, SERVER, needs_model

from backend import BIN

MOCK = f"{sys.executable} {SERVER / 'mock_engine.py'}"
NODE = shutil.which("node")
NODE_CLIENT = Path(__file__).with_name("secure_client.mjs")
CHAT = "/v1/chat/completions"
PICTURES = SERVER.parent / "fixtures" / "vision"
CANARY = "zanzibarquokka"  # in prompts and replies; must never be in a log


def b64u(b):
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def fingerprint(spki):
    return b64u(hashlib.sha256(spki).digest())


def openssl(*args, data=None):
    return subprocess.run(["openssl", *args], input=data, capture_output=True, check=True).stdout


class Key:
    """A P-256 key pair in a file, and its public key (DER)."""

    def __init__(self, d, name):
        self.path = Path(d) / f"{name}.key"
        openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(self.path))
        self.spki = openssl("ec", "-in", str(self.path), "-pubout", "-outform", "DER")
        self.fp = fingerprint(self.spki)
        self.cert = Path(d) / f"{name}.crt"

    def self_sign(self):
        openssl("req", "-x509", "-new", "-key", str(self.path), "-subj", "/CN=x", "-days", "30", "-out", str(self.cert))
        return self


def wait_for(what, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        r = what()
        if r:
            return r
        time.sleep(0.02)
    raise AssertionError("timed out")


class SecureServer:
    """`eryth server` in secure mode in a folder of its own."""

    def __init__(self, *flags, unix=False, tls=False, wait=True, env=None, files=None):
        self.dir = Path(tempfile.mkdtemp(prefix="es-", dir="/tmp"))  # a socket path must be short
        self.sock = self.dir / "run" / "e.sock"
        self.keys = self.dir / "keys"
        self.trace = self.dir / "trace"
        self.log = self.dir / "log"
        self.n_keys = 0
        self.files = files  # its limit of file descriptors: (soft, hard)
        cmd = [BIN, "server", "--model", str(MODEL_DIR), "--engine", MOCK, "--ctx", "32768", "--model-id", "mock",
               "--log-requests"]
        if unix:
            cmd += ["--unix", str(self.sock)]
        if tls:
            cmd += ["--tls", "--port", "0", "--secure-dir", str(self.keys)]
        self.cmd = cmd + [str(f) for f in flags]
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith(("MOCK_", "ERYTH_"))},
                    "MOCK_TRACE": str(self.trace), **{k: str(v) for k, v in (env or {}).items()}}
        self.start(wait)

    def start(self, wait=True):
        with open(self.log, "wb") as f:
            limit = self.files and (lambda: resource.setrlimit(resource.RLIMIT_NOFILE, self.files))
            self.proc = subprocess.Popen(self.cmd, env=self.env, stderr=f, stdout=f, preexec_fn=limit)
        if wait:
            wait_for(lambda: "engine ready" in self.logged() or self.proc.poll() is not None, 60)
            if self.proc.poll() is not None:
                raise RuntimeError(f"exited {self.proc.returncode}: {self.logged()}")
            m = re.search(r"tls://\S+:(\d+) \(key ([\w-]+)\)", self.logged())
            self.port, self.fp = (int(m[1]), m[2]) if m else (None, None)

    def logged(self):
        return self.log.read_text(errors="replace")

    def stop(self, sig=signal.SIGTERM):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
            self.proc.wait(30)

    def close(self):
        try:
            self.stop()
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)

    def cli(self, *args, ok=True):
        r = subprocess.run([BIN, *args, "--secure-dir", str(self.keys)], capture_output=True, text=True)
        if ok and r.returncode:
            raise AssertionError(r.stderr)
        return r

    def engine_state(self):
        """What the engine holds: (live ids, snapshots) after its latest command."""
        last = json.loads(self.trace.read_text().splitlines()[-1])
        return last["live"], last["snaps"]

    def commands(self, *fields):
        """The engine's commands so far; with fields: (command, *fields) of each."""
        all = [json.loads(line) for line in self.trace.read_text().splitlines()]
        return [(c["cmd"], *(c[f] for f in fields)) if fields else c["cmd"] for c in all]

    # ---- TLS clients ----
    def key(self):
        self.n_keys += 1
        return Key(self.dir, f"c{self.n_keys}")

    def tcp(self):
        return socket.create_connection(("127.0.0.1", self.port), timeout=30)

    def open_tls(self, cert=None, ca=None, change=None):
        """A TLS connection; ca: the server certificate to insist on (None: any)."""
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if ca:
            c.load_verify_locations(cadata=ca)
        else:
            c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
        if cert:
            c.load_cert_chain(cert.cert, cert.path)
        if change:
            change(c)
        return c.wrap_socket(self.tcp(), server_hostname="eryth")

    def pair_request(self, key, secret, server_fp=None, **more):
        """POST /v1/pair: (status, reply, the server's certificate)."""
        s = self.open_tls()
        der = s.getpeercert(True)
        text = f"eryth-pair-1\n{server_fp or self.fp}\n{key.fp}\n"
        r = {"public_key": base64.b64encode(key.spki).decode(),
             "proof": b64u(hmac.new(base64.urlsafe_b64decode(secret), text.encode(), "sha256").digest()), **more}
        code, body = talk(s, "POST", "/v1/pair", r)
        return code, body, ssl.DER_cert_to_PEM_cert(der)

    def pairing(self, *args):
        """`eryth pair`: the string's fields after the version."""
        out = self.cli("pair", *args).stdout.strip()
        m = re.fullmatch(r"eryth-pair:1:([\w.-]+):(\d+):([\w-]{43}):([\w-]{24})", out)
        assert m, out
        return m.groups()

    def paired(self, name=None):
        """A new client, paired."""
        k = self.key()
        host, port, fp, secret = self.pairing(*(["--name", name] if name else []))
        assert (port, fp) == (str(self.port), self.fp)
        code, r, k.server = self.pair_request(k, secret)
        assert code == 200 and r["fingerprint"] == k.fp, r
        k.cert.write_text(r["certificate"])
        return k

    def connect(self, who):
        """A connection of a paired key, or (who None) on the Unix socket."""
        if who:
            return self.open_tls(who, who.server)
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(30)
        s.connect(str(self.sock))
        return s

    def ask(self, who, method, path, body=None):
        return talk(self.connect(who), method, path, body)

    def chat(self, who, text, **more):
        code, r = self.ask(who, "POST", CHAT, chat_body(text, **more))
        assert code == 200, r
        return r

    def post(self, who, text, **more):
        """A chat request that has been sent: a function that waits for (status, reply)."""
        s = self.connect(who)
        c = http.client.HTTPConnection("eryth")
        c.sock = s
        c.request("POST", CHAT, json.dumps(chat_body(text, **more)), {"Content-Type": "application/json"})

        def reply():
            r = c.getresponse()
            with s:
                return r.status, json.loads(r.read() or b"null")
        return reply

    def stream(self, who, text, **more):
        """A streamed chat that has begun: (socket, response)."""
        s = self.connect(who)
        c = http.client.HTTPConnection("eryth")
        c.sock = s
        c.request("POST", CHAT, json.dumps(chat_body(text, stream=True, **more)), {"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200, r.read()
        return s, r


def chat_body(text, **more):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0, **more}


def talk(s, method, path, body=None):
    """One request on a connected socket: (status, JSON reply)."""
    c = http.client.HTTPConnection("eryth")
    c.sock = s
    try:
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        s.close()


@needs_model
class Secure(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", ResourceWarning)  # connections a test leaves open end with their server

    def serve(self, *a, **kw):
        s = SecureServer(*a, **kw)
        self.addCleanup(s.close)
        return s

    def refused(self, open_it):
        """Opening the connection, or the first use of it, fails: the server says nothing."""
        with self.assertRaises((ssl.SSLError, ConnectionError)) as e:
            s = open_it()
            try:
                s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
                got = s.recv(1000)
                if not got:
                    raise ConnectionError("closed")
                self.fail(f"the server answered {got!r}")
            finally:
                s.close()
        return str(e.exception)


class TestFlags(Secure):
    def run_with(self, *flags, env=None, **kw):
        s = SecureServer(*flags, wait=False, env=env, **kw)
        self.addCleanup(s.close)
        code = s.proc.wait(60)
        self.assertNotEqual(code, 0, s.logged())
        return s.logged()

    def test_flags_that_write_or_show_chats_are_refused(self):
        for flags in (["--engine-log", "/dev/null"], ["--stats-log", "/dev/null"], ["--test-hooks"],
                      ["--engine-args", "--dump-dir /tmp"], ["--engine-args", "--dump-dir=/tmp"],
                      ["--engine-args", "--nsg 2 --log-requests"], ["--engine-args", "--prefix-dir /tmp"]):
            for kind in ({"unix": True}, {"tls": True}):
                self.assertIn(flags[0], self.run_with(*flags, **kind), flags)

    def test_no_plain_http_beside_a_secure_listener(self):
        self.assertIn("--tls", self.run_with("--port", "8111", unix=True))
        self.assertIn("--tls", self.run_with("--host", "0.0.0.0", unix=True))
        self.assertIn("only with", self.run_with("--purge-idle", "5"))
        self.assertIn("only with", self.run_with("--secure-dir", "/tmp"))

    def test_an_engine_that_cannot_purge_is_refused(self):
        self.assertIn("purge", self.run_with(unix=True, env={"MOCK_NO_PURGE": 1}))

    def test_plain_http_warns_off_loopback_only(self):
        for host, warns in (("0.0.0.0", True), ("127.0.0.1", False)):
            s = self.serve("--host", host, "--port", "0")
            self.assertEqual("WARNING: plain HTTP" in s.logged(), warns, host)

    def test_plain_http_has_no_purge_route(self):
        s = self.serve("--port", "0")
        port = wait_for(lambda: listening_port(s.proc.pid))
        code, _ = talk(socket.create_connection(("127.0.0.1", port)), "POST", "/v1/cache/purge", {})
        self.assertEqual(code, 404)


def listening_port(pid):
    r = subprocess.run(["lsof", "-nP", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN", "-Fn"], capture_output=True, text=True)
    m = re.search(r"^n.*:(\d+)$", r.stdout, re.M)
    return int(m[1]) if m else None


class TestUnix(Secure):
    def test_chat_stream_and_no_tcp_port(self):
        s = self.serve(unix=True)
        self.assertIn("Mock reply", s.chat(None, "hello")["choices"][0]["message"]["content"])
        sock, r = s.stream(None, "hello")
        text = r.read().decode()
        self.assertTrue(text.endswith("data: [DONE]\n\n"))
        self.assertNotIn("\n:", text)  # padding is for the network
        sock.close()
        self.assertIsNone(listening_port(s.proc.pid))
        code, h = s.ask(None, "GET", "/health")
        self.assertEqual((code, h["cache"]["requests"]), (200, 2))
        self.assertEqual(s.ask(None, "GET", "/report")[0], 404)
        self.assertEqual(s.ask(None, "GET", "/test/state")[0], 404)

    def test_reasoning_effort(self):
        s = self.serve(unix=True)
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
            s.chat(None, "hello", reasoning_effort=effort)
        code, r = s.ask(None, "POST", CHAT, chat_body("hello", reasoning_effort="max"))
        self.assertEqual(code, 400)
        self.assertRegex(r["error"]["message"], "xhigh, high, low and off")

    def test_permissions_and_cleanup(self):
        s = self.serve(unix=True)
        mode = lambda p: stat.S_IMODE(os.lstat(p).st_mode)
        self.assertEqual((mode(s.sock), mode(s.sock.parent)), (0o600, 0o700))
        s.stop()
        self.assertFalse(s.sock.exists())
        s.start()
        s.proc.kill()  # leaves its socket, which the next one replaces
        s.proc.wait()
        self.assertTrue(s.sock.is_socket())
        s.start()
        s.chat(None, "hello")

    def test_what_is_not_ours_stays(self):
        s = self.serve(unix=True)
        s.stop()
        def foreign():
            with socket.socket(socket.AF_UNIX) as x:
                x.bind(str(s.sock))
        for make in (lambda: s.sock.write_text("notes"), foreign):
            make()
            before = os.lstat(s.sock).st_ino
            s.start(wait=False)
            self.assertNotEqual(s.proc.wait(30), 0)
            self.assertEqual(os.lstat(s.sock).st_ino, before)
            s.sock.unlink()
        s.sock.parent.chmod(0o750)
        s.start(wait=False)
        self.assertNotEqual(s.proc.wait(30), 0)
        self.assertIn("mode 750", s.logged())

    def test_a_socket_left_by_a_power_cut(self):
        s = self.serve(unix=True)
        s.proc.kill()
        s.proc.wait()
        # before the server could write down which socket it had made
        lock = s.sock.with_name(s.sock.name + ".lock")
        lock.write_text("making".ljust(63) + "\n")
        s.start()
        s.chat(None, "hello")
        self.assertEqual(lock.read_text().split()[0], str(os.lstat(s.sock).st_ino))

    def test_an_acl_that_lets_others_in_is_refused(self):
        s = self.serve(unix=True, tls=True)
        s.stop()
        for p in (s.sock.parent, s.keys, s.keys / "identity.pem"):
            subprocess.run(["chmod", "+a", "everyone allow read", str(p)], check=True)
            s.start(wait=False)
            self.assertNotEqual(s.proc.wait(30), 0, p)
            self.assertIn("chmod -N", s.logged())
            subprocess.run(["chmod", "-N", str(p)], check=True)
        s.start()
        s.chat(None, "hello")

    def test_a_volume_that_ignores_owners_is_refused(self):
        s = self.serve(unix=True, tls=True)
        s.stop()
        cmd = s.cmd
        for owners in ("off", "on"):
            with volume(s.dir, owners) as v:
                for old in (s.sock.parent, s.keys):
                    s.cmd = [c.replace(str(old), str(v / "new")) for c in cmd]
                    s.start(wait=owners == "on")
                    if owners == "off":
                        self.assertNotEqual(s.proc.wait(30), 0)
                        self.assertIn("ignores who owns", s.logged())
                        self.assertFalse((v / "new").exists())
                    s.stop()

    def test_nobody_reads_the_log(self):
        """As in `eryth server ... 2>&1 | tee log` after Ctrl-C, which ends tee too."""
        s = self.serve(unix=True)
        for ask in (False, True):
            s.stop()
            s.proc = subprocess.Popen(s.cmd, env=s.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            while b"engine ready" not in s.proc.stdout.readline():
                self.assertIsNone(s.proc.poll())
            s.chat(None, "hello")
            s.proc.stdout.close()
            if ask:
                s.chat(None, "again")
            s.proc.send_signal(signal.SIGINT)
            self.assertEqual(s.proc.wait(30), 0)
            self.assertEqual(s.engine_state(), ([], {}))
            self.assertIn("purge", s.commands()[-2:])
            self.assertFalse(s.sock.exists())

    def test_the_engine_starts_with_its_signals_as_usual(self):
        s = self.serve(unix=True)
        s.stop()
        engine = s.dir / "engine"
        engine.write_text(f"""#!/bin/sh
/usr/bin/perl -e 'print $SIG{{PIPE}} // "default"' > {s.dir}/sigpipe
exec {MOCK} "$@"
""")
        engine.chmod(0o700)
        s.cmd[s.cmd.index(MOCK)] = str(engine)
        s.start()
        self.assertEqual((s.dir / "sigpipe").read_text(), "default")

    def connected(self, s):
        """A connection on the Unix socket. macOS refuses one while 128 others wait to be accepted, which a burst can
        reach on a slow machine: tried again."""
        end = time.monotonic() + 30
        while True:
            try:
                return s.connect(None)
            except ConnectionRefusedError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.02)

    def test_more_connections_than_macos_gives_files(self):
        with more_files():
            s = self.serve("--max-connections", "320", unix=True, files=(256, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
            held = [self.connected(s) for _ in range(300)]
            for c in held:
                self.assertEqual(talk(c, "GET", "/health")[0], 200)

    def test_clients_that_leave(self):
        s = self.serve(unix=True, tls=True, env={"MOCK_TOKEN_S": 0.02})
        for who in (None, s.paired()):
            for _ in range(3):
                s.stream(who, "hello")[0].close()
            s.chat(who, "still there")

    def test_a_second_server_on_the_same_socket(self):
        s = self.serve(unix=True)
        r = subprocess.run(s.cmd, env=s.env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("another eryth server", r.stderr)
        s.chat(None, "still there")


class TestTls(Secure):
    def test_pair_chat_and_stream(self):
        s = self.serve(tls=True)
        a = s.paired("my mac")
        self.assertIn("Mock reply", s.chat(a, "hello")["choices"][0]["message"]["content"])
        sock, r = s.stream(a, "hello")
        self.assertEqual(sock.version(), "TLSv1.3")
        events = r.read().split(b"\n\n")
        self.assertIn(b"data: [DONE]", events)
        listed = s.cli("clients").stdout
        self.assertIn(f"server {s.fp}", listed)
        self.assertRegex(listed, rf"{a.fp}  \d{{4}}-\d\d-\d\d \d\d:\d\d  my mac")
        self.assertEqual(s.ask(a, "GET", "/health")[0], 200)
        code, props = s.ask(a, "GET", "/props")
        self.assertEqual((code, props["purge_idle"]), (200, 900))

    def test_streamed_events_have_one_size(self):
        s = self.serve(tls=True, env={"MOCK_SCRIPT": self.script("a</think>x incomprehensibilities y<|im_end|>")})
        sock, r = s.stream(s.paired(), "hello")
        data = r.read()
        starts = [m.start() for m in re.finditer(rb"(?m)^data: ", data)] + [len(data)]
        sizes = [b - a for a, b in zip(starts, starts[1:])]
        self.assertGreater(len(sizes), 5)
        self.assertEqual({n % 512 for n in sizes}, {0}, sizes)
        self.assertEqual(set(sizes[:-2]), {512}, "events with a token in them")

    def script(self, *replies):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            json.dump(replies, f)
        return f.name

    def test_unknown_clients_get_nothing(self):
        s = self.serve(tls=True)
        a = s.paired()
        stranger = s.key().self_sign()
        for cert, alert in ((None, "CERTIFICATE_REQUIRED"), (stranger, "ACCESS_DENIED")):
            self.refused(lambda: s.open_tls(cert))
            with self.assertRaisesRegex(ssl.SSLError, alert):  # the handshake itself fails, before any request
                s.open_tls(cert).recv(1)
        # the certificate of a paired client without its key
        thief = s.key()
        thief.cert.write_text(a.cert.read_text())
        self.assertRaises(ssl.SSLError, lambda: s.open_tls(thief))  # Python will not even load the pair
        s.chat(a, "the paired one is served")

    def test_wrong_server_key(self):
        s, other = self.serve(tls=True), self.serve(tls=True)
        a, b = s.paired(), other.paired()
        with self.assertRaises(ssl.SSLCertVerificationError):
            s.open_tls(a, b.server)

    def test_tls_1_2_is_refused(self):
        s = self.serve(tls=True)
        a = s.paired()

        def old(c):
            c.maximum_version = ssl.TLSVersion.TLSv1_2
        with self.assertRaisesRegex(ssl.SSLError, "ALERT_PROTOCOL_VERSION"):  # not for want of a good certificate
            s.open_tls(a, a.server, change=old)

    def test_plain_http_to_the_tls_port(self):
        s = self.serve(tls=True)
        c = s.tcp()
        c.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        try:
            got = c.recv(1000)
        except ConnectionError:
            got = b""
        self.assertNotIn(b"HTTP", got)
        c.close()

    def test_no_session_is_resumed(self):
        s = self.serve(tls=True)
        a = s.paired()
        c = ssl.create_default_context(cadata=a.server)
        c.load_cert_chain(a.cert, a.path)
        first = c.wrap_socket(s.tcp(), server_hostname="eryth")
        self.assertEqual(talk_open(first, "GET", "/health")[0], 200)
        session = first.session
        self.assertFalse(session and session.has_ticket)
        first.close()

    def test_a_secret_works_once(self):
        s = self.serve(tls=True)
        a, b = s.key(), s.key()
        _, _, _, secret = s.pairing()
        wrong = s.pair_request(a, b64u(bytes(18)))[:2]
        self.assertEqual(wrong[0], 403)
        self.assertEqual(s.pair_request(a, secret, server_fp=b.fp)[0], 403, "a proof for another server")
        self.assertEqual(s.pair_request(a, secret)[0], 200)
        self.refused(lambda: s.open_tls())  # no pairing is pending any more
        s.pairing()
        self.assertEqual(s.pair_request(b, secret)[:2], wrong, "a used secret, while another is pending")
        self.assertNotIn(b.fp, s.cli("clients").stdout)

    def test_an_expired_or_withdrawn_secret(self):
        s = self.serve(tls=True)
        _, _, _, secret = s.pairing()
        p = s.keys / "pairing.json"
        d = json.loads(p.read_text())
        self.assertEqual(d["expires"] - d["created"], 600)
        raw = s.open_tls()  # let in while the pairing was pending
        p.write_text(json.dumps({**d, "created": d["created"] - 601, "expires": d["expires"] - 601}))
        k = s.key()
        proof = hmac.new(base64.urlsafe_b64decode(secret), f"eryth-pair-1\n{s.fp}\n{k.fp}\n".encode(), "sha256")
        r = {"public_key": base64.b64encode(k.spki).decode(), "proof": b64u(proof.digest())}
        self.assertEqual(talk(raw, "POST", "/v1/pair", r)[0], 403)
        self.refused(lambda: s.open_tls())
        s.pairing()
        s.cli("pair", "--cancel")
        self.refused(lambda: s.open_tls())

    def test_a_client_let_in_to_pair_can_only_pair(self):
        s = self.serve(tls=True)
        s.pairing()
        for method, path in (("GET", "/health"), ("GET", "/props"), ("POST", CHAT), ("POST", "/v1/cache/purge")):
            self.assertEqual(s_talk(s, method, path)[0], 403, path)
        self.refused(lambda: s.open_tls(s.key().self_sign()))

    def test_revoke_ends_an_open_stream(self):
        s = self.serve(tls=True, env={"MOCK_TOKEN_S": 0.05, "MOCK_SCRIPT": self.script("x</think>" + "word " * 2000)})
        a, b = s.paired("one"), s.paired("two")
        sock, r = s.stream(a, "long one")
        idle = s.connect(a)
        self.assertTrue(r.read(100))
        t0 = time.monotonic()
        s.cli("clients", "revoke", "one")
        with self.assertRaises((http.client.IncompleteRead, ConnectionError, ssl.SSLError)):
            while r.read(1 << 16):
                pass
            raise ConnectionError("the stream ended")
        self.assertLess(time.monotonic() - t0, 3)
        self.assertRaises((ConnectionError, ssl.SSLError), lambda: self.first_use(idle))
        self.refused(lambda: s.open_tls(a, a.server))
        wait_for(lambda: s.engine_state() == ([], {}))  # and its cache is gone
        s.chat(b, "the other one is served")

    def first_use(self, sock):
        sock.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        if not sock.recv(100):
            raise ConnectionError("closed")

    def test_an_unreadable_client_list_lets_nobody_in(self):
        s = self.serve(tls=True)
        a = s.paired()
        f = s.keys / "clients.json"
        good = f.read_text()
        for bad in ("{", json.dumps({"version": 1, "clients": [{"fingerprint": a.fp}]}), good.replace('"version": 1', '"version": 2')):
            f.write_text(bad)
            self.refused(lambda: s.open_tls(a, a.server))
        f.write_text(good)
        f.chmod(0o644)
        self.refused(lambda: s.open_tls(a, a.server))
        f.chmod(0o600)
        s.chat(a, "readable again")

    def test_silent_and_slow_clients_do_not_block(self):
        s = self.serve("--max-connections", "4", tls=True)
        a = s.paired()
        silent = [s.tcp() for _ in range(80)]
        half = s.tcp()
        half.sendall(b"\x16\x03\x01\x02\x00\x01")  # the start of a ClientHello
        t0 = time.monotonic()
        s.chat(a, "hello")
        self.assertLess(time.monotonic() - t0, 5)
        slow = s.connect(a)
        slow.sendall(f"POST {CHAT} HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n{{".encode())
        s.chat(a, "hello")
        half.settimeout(15)
        self.assertEqual(half.recv(100), b"", "the handshake runs out of time")
        for c in (*silent, half, slow):
            c.close()

    def test_silent_connections_do_not_push_out_another_address(self):
        with more_files():
            s = self.serve("--host", "::", tls=True)
            a = s.paired()
            try:
                lone = socket.create_connection(("::1", s.port), timeout=30)
            except OSError:
                self.skipTest("no IPv6")
            silent = [s.tcp() for _ in range(300)]
            s.tcp = lambda: lone
            s.chat(a, "a slow start")
            for c in silent:
                c.close()

    def test_one_client_does_not_shut_out_the_others(self):
        s = self.serve("--max-connections", "4", tls=True)
        a, b = s.paired(), s.paired()
        held = [s.connect(a) for _ in range(4)]
        s.chat(b, "hello")
        for c in held:
            c.close()

    def test_file_descriptors_run_out(self):
        s = self.serve(tls=True, files=(64, 64))
        a, b = s.paired("greedy"), s.paired()
        held = []
        for _ in range(60):
            c = s.tcp()
            c.settimeout(1)
            held.append(c)
            s.tcp, tcp = lambda: c, s.tcp
            try:
                held.append(s.connect(a))
            except OSError:
                break
            finally:
                s.tcp = tcp
        s.chat(b, "hello")
        s.cli("clients", "revoke", "greedy")
        self.refused(lambda: s.open_tls(a, a.server))
        s.chat(b, "the other one stays paired")
        for c in held:
            c.close()

    def test_refused_pairings_are_logged_together(self):
        s = self.serve(tls=True)
        s.pairing()
        k = s.key()
        for _ in range(20):
            self.assertEqual(s.pair_request(k, b64u(bytes(18)))[0], 403)
        wait_for(lambda: "refused" in s.logged(), 3)
        time.sleep(0.7)
        self.assertLessEqual(len(re.findall("refused.*", s.logged())), 1)

    def test_both_listeners(self):
        s = self.serve(unix=True, tls=True)
        a = s.paired()
        s.chat(a, "over TLS")
        s.chat(None, "over the socket")

    def test_running_server_is_forgotten(self):
        s = self.serve(tls=True)
        s.stop()
        r = s.cli("pair", ok=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no server is running", r.stderr)
        self.assertEqual(s.pairing("--address", "mac.example:9")[:2], ("mac.example", "9"))


@contextlib.contextmanager
def volume(folder, owners):
    """A small volume mounted in a new folder in `folder`, with its files' owners respected ("on") or ignored ("off")."""
    image, at = folder / f"{owners}.dmg", folder / f"volume-{owners}"
    at.mkdir()

    def hdiutil(*a):
        r = subprocess.run(["hdiutil", *map(str, a)], capture_output=True, text=True)
        if r.returncode:
            raise unittest.SkipTest(f"hdiutil: {r.stderr.strip()}")
    hdiutil("create", "-quiet", "-size", "10m", "-fs", "HFS+", "-volname", "eryth-test", image)
    hdiutil("attach", "-quiet", "-nobrowse", "-owners", owners, "-mountpoint", at, image)
    try:
        yield at
    finally:
        subprocess.run(["hdiutil", "detach", "-quiet", "-force", str(at)])


@contextlib.contextmanager
def more_files(n=2048):
    """For a test that opens more files than macOS lets a program open at first."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, n), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def talk_open(s, method, path):
    c = http.client.HTTPConnection("eryth")
    c.sock = s
    c.request(method, path)
    r = c.getresponse()
    return r.status, json.loads(r.read())


def open_chat(s, body):
    c = http.client.HTTPConnection("eryth")
    c.sock = s
    c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read())


def talk_raw(s, data):
    with s:
        s.sendall(data)
        r = http.client.HTTPResponse(s)
        r.begin()
        return r.status, r.read()


def s_talk(s, method, path):
    return talk(s.open_tls(), method, path, {} if method == "POST" else None)


class TestCaches(Secure):
    PROMPT = "The same long question from two clients. " * 40

    def test_no_hit_across_clients(self):
        s = self.serve(unix=True, tls=True)
        a, b = s.paired(), s.paired()
        n = s.chat(a, self.PROMPT)["timings"]["prompt_n"]
        self.assertGreater(n, 300)
        for other in (b, None):
            t = s.chat(other, self.PROMPT)["timings"]
            self.assertEqual((t["cache_n"], t["prompt_n"], t["cache_source"]), (0, n, "none"))
        # each finds its own again, after others ran
        for who in (a, b, None):
            t = s.chat(who, self.PROMPT)["timings"]
            self.assertEqual((t["cache_n"], t["prompt_n"], t["cache_source"]), (n, 0, "snapshot"))
        for who in (a, b, None):
            c = s.ask(who, "GET", "/health")[1]["cache"]
            self.assertEqual((c["requests"], c["snapshots"], c["snap_hits"]), (2, 1, 1))

    def test_the_live_state_is_wiped_between_clients(self):
        s = self.serve(unix=True, tls=True)
        a = s.paired()
        s.chat(a, self.PROMPT)
        n = len(s.commands())
        s.chat(None, "short")
        self.assertEqual(s.commands()[n], "purge")

    def test_purge_empties_the_engine_for_the_caller_only(self):
        s = self.serve(unix=True, tls=True)
        a = s.paired()
        s.chat(a, self.PROMPT)
        s.chat(None, self.PROMPT)
        s.chat(None, "Another one.")
        code, r = s.ask(None, "POST", "/v1/cache/purge", {})
        self.assertEqual((code, r["purged"], r["snapshots"]), (200, True, 2))
        self.assertGreater(r["tokens"], 350)
        live, snaps = s.engine_state()
        self.assertEqual((live, len(snaps)), ([], 1))
        self.assertEqual(s.ask(None, "GET", "/health")[1]["cache"]["snapshots"], 0)
        self.assertEqual(s.chat(None, self.PROMPT)["timings"]["cache_n"], 0)
        self.assertGreater(s.chat(a, self.PROMPT)["timings"]["cache_n"], 0, "the other client's stays")
        self.assertEqual(s.ask(a, "POST", "/v1/cache/purge", {})[1]["snapshots"], 1)

    def test_purge_waits_for_the_requests_before_it(self):
        s = self.serve(unix=True, env={"MOCK_TOKEN_S": 0.05})
        sock, r = s.stream(None, self.PROMPT)
        code, p = s.ask(None, "POST", "/v1/cache/purge", {})
        self.assertEqual((code, p["snapshots"], s.engine_state()), (200, 1, ([], {})))
        self.assertIn(b"[DONE]", r.read())

    def test_a_purge_waits_for_one_chunk_at_most(self):
        s = self.serve(unix=True)
        s.chat(None, "word " * 5000)
        at = [len(json.loads(line)["live"]) for line in s.trace.read_text().splitlines() if '"cmd": "prefill"' in line]
        self.assertGreater(at[-1], 5000)
        self.assertLessEqual(max(b - a for a, b in zip([0] + at, at)), 2048, at)

    def test_an_engine_that_does_not_purge_is_ended(self):
        s = self.serve(unix=True, env={"MOCK_PURGE_FAILS": 1})
        s.chat(None, self.PROMPT)
        engine = children(s.proc.pid)
        code, r = s.ask(None, "POST", "/v1/cache/purge", {})
        self.assertEqual((code, r["purged"]), (200, True))
        self.assertFalse(set(engine) & set(children(s.proc.pid)))
        wait_for(lambda: s.ask(None, "GET", "/health")[0] == 200)
        self.assertEqual(s.chat(None, self.PROMPT)["timings"]["cache_n"], 0)

    def test_idle_purge(self):
        s = self.serve("--purge-idle", "1", unix=True, env={"MOCK_TOKEN_S": 0.1})
        s.chat(None, self.PROMPT)  # takes longer than a second: a running request is not idle
        self.assertNotEqual(s.engine_state(), ([], {}))
        wait_for(lambda: s.engine_state() == ([], {}))
        n = len(s.commands())
        time.sleep(1.5)
        self.assertEqual(len(s.commands()), n, "purged once")

    def test_an_idle_purge_closes_the_connections(self):
        s = self.serve("--purge-idle", "1", unix=True)
        used = s.connect(None)
        self.assertEqual(open_chat(used, chat_body("hello"))[0], 200)
        self.assertEqual(used.recv(1), b"")  # their buffers may hold what was asked
        refused = s.connect(None)
        self.assertEqual(open_chat(refused, chat_body("hello", temperature=-1))[0], 400)
        self.assertEqual(refused.recv(1), b"")

    def until_the_engine_dies(self, s, who, **more):
        """Its last request was answered by a new engine."""
        for i in range(20):
            s.chat(who, f"{i} {self.PROMPT}", **more)
            if "engine died" in s.logged():
                return len(s.commands())
        self.fail("the engine did not die")

    def test_purges_after_a_crash(self):
        def end(s, a):
            s.stop()
        for how in (lambda s, a: s.ask(a, "POST", "/v1/cache/purge", {}), lambda s, a: s.cli("clients", "revoke", "it"), end):
            s = self.serve(tls=True, env={"MOCK_DIE_AFTER": 16})
            a = s.paired("it")
            n = self.until_the_engine_dies(s, a)
            self.assertGreater(len(s.engine_state()[0]), 300)
            how(s, a)
            wait_for(lambda: s.engine_state() == ([], {}))
            self.assertIn("purge", s.commands()[n:])

    def test_the_next_client_after_a_crash(self):
        s = self.serve(unix=True, tls=True, env={"MOCK_DIE_AFTER": 16, "MOCK_VISION": 1})
        picture = base64.b64encode((PICTURES / "photo.jpg").read_bytes()).decode()
        ask = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}}]}]}
        n = self.until_the_engine_dies(s, s.paired(), **ask)
        again = s.chat(None, "", **ask)["timings"]
        self.assertEqual(s.commands()[n], "purge")
        self.assertEqual(again["cache_n"], 0)
        kept = s.chat(None, "", **ask)["timings"]
        self.assertGreater(again["image_decode_ms"], 1, "the picture of the other client is not kept")
        self.assertLess(kept["image_decode_ms"], again["image_decode_ms"])

    def test_a_revoked_client_is_purged_before_waiting_requests(self):
        s = self.serve(unix=True, tls=True, env={"MOCK_TOKEN_S": 0.15})
        s.chat(s.paired("gone"), self.PROMPT)
        (snap,) = s.engine_state()[1]
        waiting = [s.post(None, f"{i}") for i in range(4)]
        s.cli("clients", "revoke", "gone")
        self.assertEqual([r()[0] for r in waiting], [200] * 4)
        cmds = s.commands("name")
        answers = [i for i, (c, _) in enumerate(cmds) if c == "generate"]
        self.assertLess(cmds.index(("drop", snap)), answers[3])

    def test_a_client_gives_up_its_own_snapshots_first(self):
        s = self.serve("--snapshot-gb", "0.000022", unix=True, tls=True)  # 22,000 bytes: three of these prompts
        a = s.paired()

        def counts():
            return [s.ask(who, "GET", "/health")[1]["cache"]["snapshots"] for who in (a, None)]
        for i in range(2):
            s.chat(a, f"{i} {self.PROMPT}")
        s.chat(None, f"3 {self.PROMPT}")
        self.assertEqual(counts(), [2, 1])
        s.chat(None, f"4 {self.PROMPT}")
        self.assertEqual(counts(), [2, 1], "the newest of its own replaces the one before")
        s.chat(a, f"5 {self.PROMPT}")
        self.assertEqual(counts(), [2, 1])
        s.ask(a, "POST", "/v1/cache/purge", {})
        for i in range(3):
            s.chat(a, f"{i} {self.PROMPT}")
        s.chat(None, f"6 {self.PROMPT}")
        self.assertEqual(counts(), [2, 1], "one that has none takes the other's oldest")

    def test_a_client_has_half_of_the_queue(self):
        s = self.serve("--max-queue", "4", unix=True, tls=True, env={"MOCK_TOKEN_S": 0.1})
        a = s.paired()
        sock, r = s.stream(a, "long " * 5)  # runs; what follows waits
        waiting = [s.post(a, "hello") for _ in range(2)]
        wait_for(lambda: s.ask(None, "GET", "/health")[1]["queue"] == 2)
        code, e = s.ask(a, "POST", CHAT, chat_body("one too many"))
        self.assertEqual(code, 503)
        self.assertIn("this client", e["error"]["message"])
        other = s.post(None, "hello")
        self.assertEqual([r()[0] for r in (*waiting, other)], [200] * 3)
        sock.close()

    def test_a_client_has_half_of_the_memory_for_bodies(self):
        s = self.serve(unix=True, tls=True)
        a = s.paired()
        head = f"POST {CHAT} HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
        held = []
        for _ in range(5):  # 60 of 61 MB each, of 256 MB for all
            c = s.connect(a)
            held.append(c)
            try:
                c.sendall((head % (61 << 20)).encode() + b" " * (60 << 20))
            except OSError:  # refused
                pass
        code, r = talk_raw(s.connect(None), (head % (20 << 20)).encode() + b"x" * (20 << 20))
        self.assertEqual(code, 400, r)  # it was read, and is not JSON
        for c in held:
            c.close()

    def test_purge_at_shutdown(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            s = self.serve(unix=True, tls=True, env={"MOCK_TOKEN_S": 0.05})
            a = s.paired()
            s.chat(None, "short")
            sock, r = s.stream(a, self.PROMPT)
            s.stop(sig)
            self.assertEqual(s.engine_state(), ([], {}), sig)
            self.assertIn("prompt cache purged", s.logged())
            sock.close()


def children(pid):
    r = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


class TestLogs(Secure):
    def test_no_chat_text_in_a_log(self):
        reply = f"{CANARY}</think>{CANARY} says hi.<|im_end|>"
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            json.dump([reply] * 8, f)
        garbage = Path(f.name + ".garbage")
        s = self.serve(unix=True, env={"MOCK_SCRIPT": f.name, "MOCK_REFUSE_SEED": 7, "MOCK_GARBAGE": garbage})
        self.assertIn(CANARY, s.chat(None, CANARY)["choices"][0]["message"]["content"])
        s.stream(None, CANARY)[1].read()
        for more in ({"temperature": CANARY}, {"stop": [1, CANARY]}, {"response_format": {"type": CANARY}}, {"seed": 7},
                     {"tools": [{"type": CANARY}], "messages": [{"role": CANARY, "content": CANARY}]}):
            code, r = s.ask(None, "POST", CHAT, {**chat_body(CANARY), **more})
            self.assertIn(code, (200, 400, 500), r)
        garbage.touch()
        s.chat(None, CANARY)
        s.stop()
        self.assertIn("prompt", s.logged())
        self.assertNotIn(CANARY, s.logged())


@unittest.skipUnless(NODE, "needs node")
class TestNode(Secure):
    def node(self, *args, ok=True):
        r = subprocess.run([NODE, str(NODE_CLIENT), *map(str, args)], capture_output=True, text=True, timeout=60)
        if not ok:
            self.assertNotEqual(r.returncode, 0, r.stdout)
            return r.stderr
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_documented_steps(self):
        s = self.serve(unix=True, tls=True)
        saved = s.dir / "server.json"
        string = s.cli("pair").stdout
        self.node("pair", string[:50] + "\n" + string[50:], saved, "node client")
        self.assertIn("node client", s.cli("clients").stdout)
        for to in (saved, s.sock):
            r = self.node("chat", to, "Hello from Node.")
            self.assertIn("Mock reply", r["content"])
            self.assertEqual((r["finish"], r["timings"]["cache_n"]), ("stop", 0))
            self.assertGreater(self.node("chat", to, "Hello from Node.")["timings"]["cache_n"], 0)
            self.assertEqual(self.node("purge", to)["snapshots"], 1)
            self.assertEqual(self.node("chat", to, "Hello from Node.")["timings"]["cache_n"], 0)
        # what a client sees when it is refused
        err = self.node("pair", string, s.dir / "again", ok=False)
        self.assertRegex(err, "(?i)alert|closed|reset|hang up")
        s.cli("clients", "revoke", "node client")
        err = self.node("chat", saved, "Hello?", ok=False)
        self.assertRegex(err, "(?i)alert|closed|reset|hang up")

    def test_another_servers_key(self):
        s, other = self.serve(tls=True), self.serve(tls=True)
        saved = s.dir / "server.json"
        self.node("pair", s.cli("pair").stdout, saved)
        d = json.loads(saved.read_text())
        saved.write_text(json.dumps({**d, "port": other.port}))
        self.assertIn("DEPTH_ZERO_SELF_SIGNED_CERT", self.node("chat", saved, "Hello?", ok=False))
        # a pairing string that names a server, answered by another: nothing is sent to it
        string = s.cli("pair").stdout.replace(f":{s.port}:", f":{other.port}:")
        other.pairing()
        self.assertIn("not the server that made", self.node("pair", string, s.dir / "x", ok=False))
        self.assertEqual(other.cli("clients").stdout.count("\n"), 2)
        time.sleep(0.7)
        self.assertNotIn("refused", other.logged())


if __name__ == "__main__":
    unittest.main()
