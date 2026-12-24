"""(Lapilli) --web-port is refused at start (serve/web_port.py, WEB_PORT_REFUSED), on the command line and in a --config file:
Lapilli's page calls all its routes on the server's port, so on a port of its own it would not work, and its routes would stay
on --port. Basalt's own checks of the two flags come first (serve/tests/test_serve_split.py)."""
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFUSED = "--web-port: Lapilli does not take it yet."


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(*argv):
    """A mock-engine start with `argv`: its exit status and stderr; None for the status when it listens instead."""
    try:
        r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", *argv], cwd=ROOT, capture_output=True,
                           text=True, timeout=30)
    except subprocess.TimeoutExpired as e:
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return None, err
    return r.returncode, r.stderr


class WebPortRefused(unittest.TestCase):
    def assert_refused(self, code, err):
        self.assertIsNotNone(code, f"the server started and listened: --web-port was not refused\n{err}")
        self.assertEqual(code, 2, err)
        self.assertIn(f"[server] error: {REFUSED}", err)
        for words in ("calls all its routes on the server's port", "--host 127.0.0.1", "--api-key", "--web-host",
                      '"web-port" and "web-host" in a --config file'):
            self.assertIn(words, err)

    def test_the_command_line_is_refused(self):
        self.assert_refused(*_start("--port", str(_free_port()), "--web-port", str(_free_port())))

    def test_with_a_web_host_too(self):
        self.assert_refused(*_start("--port", str(_free_port()), "--web-host", "127.0.0.1", "--web-port", str(_free_port())))

    def test_a_config_file_is_refused_the_same_way(self):
        with tempfile.TemporaryDirectory() as d:
            for server in ({"web-port": _free_port()}, {"web-host": "127.0.0.1", "web-port": _free_port()}):
                with self.subTest(server=server):
                    path = Path(d) / "basalt.json"
                    path.write_text(json.dumps({"version": 2, "server": {"port": _free_port(), **server},
                                                "models": [{"model": "m.basalt"}]}), encoding="utf-8")
                    self.assert_refused(*_start("--config", str(path)))


if __name__ == "__main__":
    unittest.main()
