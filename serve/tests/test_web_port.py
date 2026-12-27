"""(Lapilli, v0.18) The page on a port of its own, --web-port.

The table (serve/web_port.py) against the code: every route the handler answers has one side, and every call of the pages' scripts goes
to it. Then the real door: servers started as a user starts them, `python -m serve.server` with the scripted engine, http and https, with
a key and without. Every route is asked on both ports, and of the same server on one port: its own side answers what that one
answers, the other side 404."""
from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
from pathlib import Path

from serve import doctor, web_port as W
from serve.handler import V1_V1_ALIASES, unimplemented_family
from serve.util import websocket

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "serve" / "web"
KEY = "k3y"
NAMED = frozenset().union(*W.ROUTES.values())
JOB_ENDS = {"/cancel", "/video", "/poster"}                  # the ends of an image job's routes, which are not routes
NODE = shutil.which("node")
# The page's Api (lapilli-refus.js) over the few globals it reads: what window.BT_API_ORIGIN says, which ports answer, what it is told
API_HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, texte] = process.argv.slice(-2), cas = JSON.parse(texte), dits = [], demandes = [];
const doc = {documentElement: {}, getElementById: () => null, querySelectorAll: () => [], querySelector: () => null};
const c = vm.createContext({document: doc, console, URL, history: {replaceState() {}}, localStorage: {getItem: () => cas.langue, setItem() {}},
  location: {hash: "", pathname: "/", search: "", origin: cas.page, protocol: new URL(cas.page).protocol}, window: cas.api ? {BT_API_ORIGIN: cas.api} : {},
  echecs: cas.echecs, fetch: async (u) => { demandes.push(u); if (cas.health === null) throw new TypeError("no answer"); return {ok: cas.health === 200}; },
  annonce: (genre, titre, texte, ms, action) => { dits.push([genre, titre, texte, ms, action.libelle]); return {remove: () => dits.push("gone")}; }});
for (const f of ["lapilli-langue.js", "lapilli-refus.js"]) vm.runInContext(fs.readFileSync(path.join(web, f), "utf8"), c);
c.e = cas.statut ? {statut: cas.statut} : new TypeError("no answer");
(async () => {
  const adresses = vm.runInContext('[Api.vers("metrics?experts=full"), Api.vers("v1/chat/completions"), Api.base()]', c);
  await vm.runInContext("Api.perdue(e)", c); await vm.runInContext("Api.perdue(e)", c);             // said once
  vm.runInContext("Api.retrouvee()", c); vm.runInContext("Api.retrouvee()", c);
  console.log(JSON.stringify({adresses: [...adresses], dits, demandes}));
})();
"""


def handlers_routes() -> dict[str, str]:
    """Every string of the handler's modules written like a route -> where it is."""
    found: dict[str, str] = {}
    for f in sorted((ROOT / "serve").glob("handler*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"/[\w.-]+(/[\w.-]*)*", node.value):
                found.setdefault(node.value, f"{f.name}:{node.lineno}")
    return {route: at for route, at in found.items() if route not in JOB_ENDS and route not in V1_V1_ALIASES}


def first_argument(js: str, at: int) -> str:
    """The text of a call's first argument, from just after its opening parenthesis."""
    depth, i, inside = 0, at, []
    while i < len(js):
        c = js[i]
        if inside and inside[-1] != "{":                     # in a string
            if c == "\\":
                i += 1
            elif inside[-1] == "`" and js.startswith("${", i):
                inside.append("{")
                i += 1
            elif c == inside[-1]:
                inside.pop()
        elif c in "\"'`":
            inside.append(c)
        elif inside and c == "}":                            # the end of a template's ${...}
            inside.pop()
        elif not inside and c in "([{":
            depth += 1
        elif not inside and depth and c in ")]}":
            depth -= 1
        elif not inside and not depth and c in ",)":
            return js[at:i]
        i += 1
    raise AssertionError("a call without an end")


class Table(unittest.TestCase):
    def test_every_route_of_the_handler_has_a_side(self):
        routes = handlers_routes()
        self.assertGreater(len(routes), 90)                  # they are read, not missed
        under = tuple(start for starts in W.UNDER.values() for start in starts)
        for route, at in routes.items():
            if unimplemented_family(route) == route:         # refused as OpenAI's, whatever it is: W.V1
                continue
            named = route in NAMED or route == W.V1 or route.startswith(under) \
                or route.endswith("/") and any(r.startswith(route) for r in NAMED)        # a family, each of its routes named
            self.assertTrue(named, f"{route} ({at}) has no side: name it in serve/web_port.py, on the page's port or on the API's")

    def test_a_route_has_one_side_only(self):
        sides = list(W.ROUTES.values())
        self.assertEqual(sum(map(len, sides)), len(NAMED))
        self.assertEqual({W.side(r) for r in ("/models/load", "/v1/unload")}, {W.WEB})     # under the API's /models/ and /v1/, and the page's
        self.assertEqual({W.side(r) for r in ("/models/x", "/v1/models/x", "/v1/brand/new")}, {W.API})

    def test_the_table_names_no_route_that_is_gone(self):
        self.assertEqual({r for r in NAMED if r and r not in handlers_routes()}, set())

    def test_a_route_without_a_side_answers_on_neither_port(self):
        self.assertIsNone(W.side("/api/brand-new"))
        self.assertEqual([W.serves("/api/brand-new", s) for s in (W.WEB, W.API, None)], [False, False, True])

    def test_the_scripts_call_each_route_on_its_side(self):
        """The page's own routes where the page is, the API's at window.BT_API_ORIGIN (Api.vers in Lapilli's scripts)."""
        variables = {("app.js", "path"), ("chat.js", "url"), ("monitor.js", "path"), ("topbar.js", "path"), ("topbar.js", "path()"),       # whose addresses are
                     ("lapilli-voix-carte.js", "chemin"), ("lapilli.js", "f")}                 # api/... strings, read below, or the page's files
        read = 0
        for f in sorted(WEB.glob("*.js")):
            js, calls = f.read_text(encoding="utf-8"), []
            for m in re.finditer(r"\bfetch\(", js):
                call = first_argument(js, m.end())
                addresses = re.findall(r"(?<!=== )[\"'`]([\w./-]+)[^\"'`]*[\"'`]", call.replace('"undefined"', ""))
                if not addresses:
                    self.assertIn((f.name, call), variables, f"{f.name} fetches {call}: which side is it on?")
                calls += [(a, "Api.vers(" in call or "BT_API_ORIGIN" in call) for a in addresses]
            for m in re.finditer(r"[\"'`]((?:api|v1)/[\w./-]*)", js):                         # and those kept for later
                calls.append((m[1], bool(re.search(r"(Api\.vers\(|BT_API_ORIGIN \|\| \"\"\) \+ )$", js[:m.start()]))))
            for address, there in calls:
                path = "/" + address
                sides = {W.side(path)} if not path.endswith("/") else {W.side(r) for r in NAMED if r.startswith(path)} or {W.side(path + "x")}
                self.assertIn(sides, [{W.API}] if there else [{W.WEB}, {W.BOTH}], f"{f.name} calls {address} on the wrong side")
                read += 1
        self.assertGreater(read, 80)


@unittest.skipUnless(NODE, "node is not installed")
class ThePagesApi(unittest.TestCase):
    def play(self, **case) -> dict:
        case = {"langue": "en", "page": "http://pc:81", "api": "http://pc:80/", "health": 200, "echecs": 3, "statut": 0, **case}
        r = subprocess.run([NODE, "-e", API_HARNESS, "--", str(WEB), json.dumps(case)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout)

    def test_on_one_port_everything_is_where_the_page_is(self):
        got = self.play(api="")
        self.assertEqual(got["adresses"], ["metrics?experts=full", "v1/chat/completions", "http://pc:81"])
        self.assertEqual((got["dits"], got["demandes"]), ([], []))             # nothing answers: "Server unreachable", as before

    def test_with_its_own_port_the_api_is_where_the_server_says(self):
        self.assertEqual(self.play()["adresses"], ["http://pc:80/metrics?experts=full", "http://pc:80/v1/chat/completions", "http://pc:80"])

    def test_it_says_which_address_does_not_answer_while_it_does_not(self):
        for page, api, en, fr in (("http://pc:81", "http://pc:80/", "firewall", "pare-feu"), ("https://pc:81", "https://pc:80/", "certificate", "certificat")):
            for langue, word in (("en", en), ("fr", fr)):
                (genre, titre, texte, ms, bouton), gone = self.play(langue=langue, page=page, api=api)["dits"]
                self.assertEqual((genre, ms, gone), ("alerte", 0, "gone"))     # it stays until the API answers again
                self.assertIn(f" {api[:-1]}, ", texte)
                self.assertIn(word, texte)
                self.assertEqual((titre, bouton), ("The model does not answer this device", "Open this address") if langue == "en"
                                 else ("Le modèle ne répond pas à cet appareil", "Ouvrir cette adresse"))

    def test_it_says_nothing_of_it_when_the_server_is_away_or_answers(self):
        for case in ({"health": None}, {"health": 503}, {"statut": 503}, {"echecs": 0}):       # stopped, starting, a refusal, back already
            self.assertEqual(self.play(**case)["dits"], [], case)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Served:
    """A server's two ports (the same one without --web-port), and how to ask them."""

    def __init__(self, home: Path, api: int, web: int):
        self.home, self.api, self.web = home, api, web

    def trusting(self) -> ssl.SSLContext:
        """What a browser that accepted the server's own certificate has: this one, and no other."""
        return ssl.create_default_context(cafile=str(self.home / ".cache" / "basalt" / "lapilli-page" / "https" / "cert.pem"))

    def ask(self, port: int, method: str, path: str, body=b"{}", secure=False, host="127.0.0.1", **headers) -> tuple:
        """(status, headers, body); the body of a stream, which has no end, is left out."""
        c = http.client.HTTPSConnection(host, port, timeout=30, context=self.trusting()) if secure \
            else http.client.HTTPConnection(host, port, timeout=30)
        try:
            headers = {k.replace("_", "-"): v for k, v in headers.items()}
            if method == "POST":
                headers.setdefault("Content-Type", "application/json")
            c.request(method, path or "/", body if method == "POST" else None, headers)
            r = c.getresponse()
            return r.status, r.headers, b"" if "event-stream" in r.headers.get("Content-Type", "") else r.read()
        finally:
            c.close()


@contextlib.contextmanager
def served(*argv, split=True):
    """A server as a user starts it, in a home folder of its own, with all that Lapilli's page can show set up: images, voice, models."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        home, api, web = Path(d), free_port(), free_port()
        ports = ["--port", str(api), *(["--web-port", str(web)] if split else [])]
        there = ["--images-server", sys.executable, "--images-models", str(home / "images"), "--voice-dir", str(home / "voice"),
                 "--models-dir", str(home / "models")]
        with open(home / "log.txt", "wb") as log:
            p = subprocess.Popen([sys.executable, "-B", "-m", "serve.server", "--mock-engine", *ports, *there, *argv], cwd=ROOT,
                                 env={**os.environ, "HOME": d, "USERPROFILE": d}, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            s = Served(home, api, web if split else api)
            end = time.monotonic() + 60
            while True:
                with contextlib.suppress(OSError):
                    if "--host" in argv or s.ask(api, "GET", "/health")[0] == 200:
                        break
                if p.poll() is not None or time.monotonic() > end:
                    raise AssertionError(f"the server does not answer:\n{(home / 'log.txt').read_text(errors='replace')}")
                time.sleep(0.1)
            yield s
        finally:
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def says(answer: tuple) -> tuple:
    """An answer without what one server does not share with the next (times, counts): its status, its kind, an error's words."""
    status, headers, body = answer
    kind = headers.get("Content-Type", "")
    if not kind.startswith("application/json"):
        return status, kind
    data = json.loads(body)
    if isinstance(data, dict) and "error" in data:
        return status, json.dumps(data["error"])
    return status, " ".join(sorted(data)) if isinstance(data, dict) else type(data).__name__


NOT_HERE = (404, '{"message": "not found"}')


def each_route():
    """(path, side) of every route the table names, one of each that takes a name, and two the server does not have."""
    last = ("/pause", "/sleep", "/wake")                     # they change what the others answer
    for side, paths in W.ROUTES.items():
        yield from ((p, side) for p in sorted(paths) if p not in last)
    yield from ((p, W.WEB) for p in last)
    file = {"/web/": "lapilli.js", "/fonts/": next((WEB / "fonts").glob("*.woff2")).name}
    for side, starts in W.UNDER.items():
        yield from ((start + file.get(start, "x"), side) for start in starts)
    yield from ((f"/api/images/jobs/x{end}", W.WEB) for end in sorted(JOB_ENDS))
    yield from ((p, W.API) for p in ("/v1/embeddings", "/v1/brand/new"))


class BothPorts(unittest.TestCase):
    def check(self, split: Served, one: Served, **how) -> None:
        wrong, asked = [], 0
        for path, side in each_route():
            here = {W.WEB: (split.web,), W.API: (split.api,), W.BOTH: (split.web, split.api)}[side]
            alone = {}
            for method in ("GET", "POST"):
                alone[method] = says(one.ask(one.api, method, path, **how))
                for port in (split.web, split.api):
                    got, due = says(split.ask(port, method, path, **how)), alone[method] if port in here else NOT_HERE
                    asked += 1
                    if got != due:
                        wrong.append(f"{method} {path or '/'} on the {'page' if port == split.web else 'API'}'s port: {got}, not {due}")
            if all(a == NOT_HERE for a in alone.values()):
                wrong.append(f"{path}: nothing answers it on one port")
        self.assertGreater(asked, 300)
        self.assertEqual(wrong, [], "\n" + "\n".join(wrong))

    def test_without_a_key(self):
        with served() as split, served(split=False) as one:
            self.check(split, one)

    def test_with_a_key_http_and_https(self):
        with served("--api-key", KEY, "--https") as split, served("--api-key", KEY, "--https", split=False) as one:
            for secure in (False, True):
                with self.subTest(secure=secure, key=False):
                    self.check(split, one, secure=secure)
                with self.subTest(secure=secure, key=True):
                    self.check(split, one, secure=secure, Authorization=f"Bearer {KEY}")


class TheDocument(unittest.TestCase):
    """/docs sends a route where the document it read says: "Try it out" must reach it from either port."""

    def tries(self, s: Served, port: int, host="127.0.0.1") -> list[tuple]:
        """Each route of the document this port gives, and the port a try of it goes to."""
        at = f"http://{host}:{port}/openapi.json"
        doc = json.loads(s.ask(port, "GET", "/openapi.json", host=host)[2])
        out = []
        for path, item in doc["paths"].items():
            to = urllib.parse.urlsplit(urllib.parse.urljoin(at, item.get("servers", doc["servers"])[0]["url"]))
            self.assertEqual((to.scheme, to.path), ("http", "/"), path)
            out.append((path.replace("{model}", "x"), to.hostname, to.port))
        return out

    def test_a_route_is_tried_where_it_answers(self):
        with served() as s:
            page, api = self.tries(s, s.web), self.tries(s, s.api)
            for port, routes in ((s.web, page), (s.api, api)):
                mine = {"Origin": f"http://127.0.0.1:{port}"}
                for path, host, to in routes:
                    status, headers, _ = s.ask(to, "OPTIONS", path, host=host, **mine)
                    self.assertEqual(status, 204, f"{path} of the document on {port}, tried on {to}")
                    if to != port:                           # another origin than the document's: the browser asks before it tries
                        self.assertEqual(headers.get("Access-Control-Allow-Origin"), mine["Origin"], path)
            self.assertEqual({to for _, _, to in api}, {s.api})                                  # the published port names no other
            self.assertEqual({p for p, *_ in page} - {p for p, *_ in api}, {p for p, *_ in page if W.side(p) == W.WEB})
        with served(split=False) as one:
            self.assertEqual({p for p, *_ in self.tries(one, one.api)}, {p for p, *_ in page})
            self.assertNotIn(b'"servers": [{"url": "//', one.ask(one.api, "GET", "/openapi.json")[2])


class ThePage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = cls.enterClassContext(served("--api-key", KEY, "--https", "--cors-origin", "https://app.example"))
        cls.key = {"Authorization": f"Bearer {KEY}"}

    def test_it_is_told_where_the_api_is(self):
        for path in ("/", "/dashboard", "/api-monitor"):
            _, headers, page = self.s.ask(self.s.web, "GET", path)
            page = page.decode()
            told = page.index(f'":{self.s.api}/"')
            self.assertLess(page.rindex("window.BT_API_ORIGIN = ", 0, told), page.index('src="web/'))        # before any script that calls
            self.assertEqual(page.count("BT_API_ORIGIN"), 1)
            name = base64.b64encode(hashlib.sha256(re.search(r"<script>(window\.BT_API_ORIGIN.*?)</script>", page)[1].encode()).digest())
            self.assertIn(f"'sha256-{name.decode()}'", headers["Content-Security-Policy"])                   # or the browser does not run it
        with served(split=False) as one:
            self.assertNotIn(b"BT_API_ORIGIN", one.ask(one.api, "GET", "/")[2])

    def test_its_origin_may_read_the_api_and_no_other(self):
        mine, app = [f"{scheme}://127.0.0.1:{self.s.web}" for scheme in ("http", "https")], "https://app.example"
        others = [f"http://127.0.0.1:{self.s.web + 1}", f"http://evil.example:{self.s.web}", "null"]
        for path in ("/metrics", "/metrics?experts=full", "/props", "/slots", "/tokenize", "/v1/chat/completions", "/v1/messages/count_tokens",
                     "/v1/answer_now"):
            for origin in (*mine, app, *others):
                due = origin if origin in mine or origin == app and path.startswith("/v1/") else None
                asks = {"Access_Control_Request_Method": "POST", "Access_Control_Request_Headers": "authorization,content-type"}
                status, headers, _ = self.s.ask(self.s.api, "OPTIONS", path, Origin=origin, **asks)
                self.assertEqual((status, headers.get("Access-Control-Allow-Origin")), (204, due), (path, origin))
                if due:
                    self.assertEqual(headers["Access-Control-Allow-Headers"], "authorization,content-type")
                for method in ("GET", "POST"):               # an error too: the page says what it is
                    headers = self.s.ask(self.s.api, method, path, Origin=origin, **self.key)[1]
                    self.assertEqual(headers.get("Access-Control-Allow-Origin"), due, (method, path, origin))

    def test_a_message_from_the_page(self):
        body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": False}).encode()
        for secure, scheme in ((False, "http"), (True, "https")):
            origin = f"{scheme}://127.0.0.1:{self.s.web}"
            status, headers, out = self.s.ask(self.s.api, "POST", "/v1/chat/completions", body, secure=secure, Origin=origin, **self.key)
            self.assertEqual((status, headers["Access-Control-Allow-Origin"]), (200, origin), out)
            self.assertTrue(json.loads(out)["choices"][0]["message"]["content"])

    def test_what_it_keeps_is_not_on_the_published_port(self):
        origin = {"Origin": f"http://127.0.0.1:{self.s.web}"}
        kept = {"id": "c1", "titre": "Mine", "modifie": 5, "messages": [{"role": "user", "texte": "a secret"}]}
        for path, body in (("share", {"on": True}), ("put", {"conversation": kept}), ("list", {}), ("get", {"ids": ["c1"]})):
            path, body = f"/api/conversations/{path}", json.dumps(body).encode()
            status, _, out = self.s.ask(self.s.web, "POST", path, body, **origin, **self.key)
            self.assertEqual(status, 200, (path, out))
            self.assertEqual(says(self.s.ask(self.s.api, "POST", path, body, **self.key)), NOT_HERE, path)
        self.assertIn(b"a secret", out)

    def test_another_page_changes_nothing(self):
        """Each port keeps its own checks: the page's routes take its own address only, the API's port's page is not it."""
        for origin in (f"http://127.0.0.1:{self.s.api}", "http://evil.example", "https://app.example"):
            for path in ("/api/conversations/list", "/api/models/remove", "/api/engine-settings", "/api/voice", "/api/voice/talk", "/pause", "/v1/unload"):
                self.assertEqual(self.s.ask(self.s.web, "POST", path, Origin=origin, **self.key)[0], 403, (path, origin))

    def test_the_voice_is_on_the_pages_port(self):
        ws = websocket.connect("127.0.0.1", self.s.web, "/api/voice/ws", timeout=10)
        try:
            ws.send_text(json.dumps({"type": "start"}))      # without the key: the conversation is refused, not the connection
            self.assertIsNone(ws.receive())
            self.assertEqual(ws.close_code, 1008)
        finally:
            ws.close()
            ws.rfile.close()
            ws.sock.close()
        with self.assertRaisesRegex(websocket.WebSocketError, "404"):
            websocket.connect("127.0.0.1", self.s.api, "/api/voice/ws", timeout=10)

    def test_the_voice_card_gives_the_pages_https_address(self):
        door = json.loads(self.s.ask(self.s.web, "GET", "/api/voice", **self.key)[2])["door"]
        self.assertEqual(door, {"on": True, "own": True, "hosts": [], "port": self.s.web})      # hosts: this PC only
        with served("--api-key", KEY, "--host", "127.0.0.2", "--web-host", "127.0.0.3") as s:   # each on an address of its own
            end = time.monotonic() + 60
            while time.monotonic() < end:
                with contextlib.suppress(OSError):
                    if s.ask(s.web, "GET", "/health", host="127.0.0.3")[0] == 200:
                        break
                time.sleep(0.1)
            door = json.loads(s.ask(s.web, "GET", "/api/voice", host="127.0.0.3", **self.key)[2])["door"]
            self.assertEqual((door["hosts"], door["port"]), (["127.0.0.3"], s.web))
            self.assertIn(f'("127.0.0.2" || location.hostname) + ":{s.api}/"'.encode(), s.ask(s.web, "GET", "/", host="127.0.0.3")[2])
            self.assertIn(f'"//127.0.0.2:{s.api}/"'.encode(), s.ask(s.web, "GET", "/openapi.json", host="127.0.0.3")[2])


class Starts(unittest.TestCase):
    """Each way to give the page its port: what the server does with it, and that the doctor says the same beforehand."""

    def doctor(self, *argv) -> dict:
        return {name: (ok, text) for name, ok, text in doctor.settings_checks(["--mock-engine", *argv]) if name != "model"}

    def start(self, *argv, ports=(), **how) -> str | None:
        """Start a server: the error it stops with, or None once it answers on every one of `ports`."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d, open(Path(d) / "log.txt", "w+b") as log:
            p = subprocess.Popen([sys.executable, "-B", "-m", "serve.server", "--mock-engine", *argv], cwd=ROOT,
                                 env={**os.environ, "HOME": d, "USERPROFILE": d}, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **how)
            try:
                silent, end = set(ports), time.monotonic() + 60
                while silent and p.poll() is None:
                    self.assertLess(time.monotonic(), end, f"nothing answers on {silent}")
                    for port in sorted(silent):
                        with contextlib.suppress(OSError):
                            silent -= {port} if Served(Path(d), port, port).ask(port, "GET", "/health")[0] == 200 else set()
                    time.sleep(0.05)
                if not silent:
                    return None
                self.assertEqual(p.returncode, 2)
                log.seek(0)
                return re.search(r"\[server\] error: (.*)", log.read().decode(errors="replace"))[1].strip()
            finally:
                if p.poll() is None:
                    p.terminate()
                p.wait(timeout=20)

    def test_the_doctor_says_what_the_server_does(self):
        with tempfile.TemporaryDirectory() as d, socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            taken = str(other.getsockname()[1])

            def config(**server) -> list[str]:
                at = Path(d) / f"{len(list(Path(d).iterdir()))}.json"
                at.write_text(json.dumps({"version": 2, "server": server, "models": [{"model": "m.basalt"}]}), encoding="utf-8")
                return ["--config", str(at)]
            alone = "--web-host needs --web-port N"          # and with the flag it names, the server starts: the way after it
            # page: True, on its own port; None, beside the API; else why the server does not start
            for way, page in ((lambda p, w: ["--port", p, "--web-port", w], True),
                              (lambda p, w: config(port=int(p), **{"web-port": int(w)}), True),
                              (lambda p, w: [*config(port=int(p)), "--web-port", w], True),
                              (lambda p, w: ["--port", p, "--web-host", "127.0.0.1"], alone),
                              (lambda p, w: ["--port", p, "--web-host", "127.0.0.1", "--web-port", w], True),
                              (lambda p, w: config(port=int(p), **{"web-host": "127.0.0.1"}), alone),
                              (lambda p, w: ["--port", p, "--web-port", p], "--web-port must differ from --port"),
                              (lambda p, w: ["--port", p, "--web-port", taken], f"port {taken} is in use (--web-port N)"),
                              (lambda p, w: ["--port", p], None)):
                port, web = str(free_port()), str(free_port())
                argv = way(port, web)
                with self.subTest(argv=argv):
                    due = {"port": (True, f"port {port} on 127.0.0.1 is free")}
                    if page is not None:
                        due["web_port"] = (True, f"port {web} on 127.0.0.1 is free") if page is True else (False, page)
                    self.assertEqual(self.doctor(*argv), due)
                    ends = self.start(*argv, ports=[int(port), int(web)] if page is True else [int(port)])
                    self.assertEqual(ends, page if isinstance(page, str) else None)

    def test_the_doctor_of_a_server_that_runs(self):
        """`basalt doctor` beside the server: its two ports are in the right hands. Another program on the page's is a problem."""
        with served() as s, socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            taken = other.getsockname()[1]
            self.assertEqual(self.doctor("--port", str(s.api), "--web-port", str(s.web)),
                             {"port": (True, f"port {s.api} on 127.0.0.1: this server"), "web_port": (True, f"port {s.web} on 127.0.0.1: this server")})
            for web, why in ((taken, f"port {taken} is in use (--web-port N)"), (s.api, "--web-port must differ from --port"),
                             (70000, "--web-port 70000 must be between 0 and 65535")):
                self.assertEqual(self.doctor("--port", str(s.api), "--web-port", str(web))["web_port"], (False, why))
            # a second server that wants the first one's page port does not get it
            self.assertEqual(self.doctor("--port", str(free_port()), "--web-port", str(s.web))["web_port"], (False, f"port {s.web} is in use (--web-port N)"))

    @unittest.skipUnless(sys.platform == "linux", "a listening socket on a descriptor is a Linux thing")
    def test_a_socket_passed_in_leaves_port_to_the_page(self):
        """--listen-fd replaces --host and --port: the page may have the port they name (8080 when they are left out)."""
        with socket.socket() as api:
            api.bind(("127.0.0.1", 0))
            api.listen()
            web, fd = str(free_port()), api.fileno()
            argv = ["--listen-fd", str(fd), "--port", web, "--web-port", web]
            self.assertEqual(self.doctor(*argv)["web_port"], (True, f"port {web} on 127.0.0.1 is free"))
            self.assertIsNone(self.start(*argv, ports=[api.getsockname()[1], int(web)], pass_fds=[fd]))


if __name__ == "__main__":
    unittest.main()
