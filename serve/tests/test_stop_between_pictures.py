"""(Lapilli) A client that leaves while the pictures or the video of its message are read: what comes after the picture (or the group of
the video) under way is left out, the next request does not wait for it, and the pictures already read are kept for a next try. The engine
is a stand-in that takes ENC and ENCV lines as src/program/serve/session_swap.cpp does, half a second a picture or a group, and hears a
STOP between two; no card, no model."""
import base64
import json
import socket
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.process import ProcessEngine
from serve.engine.vision import EngineVision
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
ENGINE = r'''import queue, shlex, sys, threading, time
from pathlib import Path
seen, slots = (sys.argv[sys.argv.index(k) + 1] for k in ('--seen', '--max-running'))
seen, slots = Path(seen), int(slots)
commands, stop = queue.Queue(), threading.Event()
def reader():
    for line in sys.stdin:
        line = line.strip()
        if line == 'STOP':
            stop.set()
            continue
        if line.startswith(('ENC', 'GEN', 'BGEN')):
            stop.clear()
        commands.put(line)
    commands.put('QUIT')
threading.Thread(target=reader, daemon=True).start()
if slots:
    print(f'INFO batch_slots={slots}', flush=True)
print('VIDEO on a stand-in', flush=True)
print('READY 4096 stop', flush=True)
held = 0
for line in iter(commands.get, 'QUIT'):
    if line.startswith('PROMPTI'):                 # with batch slots: a held prompt, then matched against the idle slots
        held += 1
        print(f'PROMPT {held} {len(line.split()[-1].split(","))}', flush=True)
    elif line.startswith('PMATCH '):
        print('PMATCH ' + line.split()[1] + ' 0:0' * slots, flush=True)
    elif line.startswith('ENC '):
        words, replies = shlex.split(line)[1:], []
        for picture, out in zip(words[::2], words[1::2]):
            if stop.is_set():
                replies.append('ENC ERR stopped')
                break
            with seen.open('a') as f:
                f.write(Path(picture).read_bytes()[-1:].decode())
            time.sleep(.5)
            Path(out).write_bytes(b'rows')
            replies.append('ENC OK 4 2 2 500')
        print('\n'.join(replies), flush=True)
    elif line.startswith('ENCV '):
        Path(shlex.split(line)[2]).write_bytes(b'rows')
        for group in range(4):
            if stop.is_set():
                break
            with seen.open('a') as f:
                f.write('v')
            time.sleep(.5)
        print('ENC ERR stopped' if stop.is_set() else 'ENC OK 4 2 2 2000 0.5,1.5,2.5,3.5', flush=True)
    elif line.startswith(('GEN', 'BGEN')):
        print('T 90\nDONE 1 20 1 1 stop', flush=True)
        if line.startswith('BGEN'):
            print(f'BADM {line.split()[1]} 0', flush=True)
'''


class StopBetweenPictures(unittest.TestCase):
    def start(self, slots):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.seen = Path(tmp.name) / "engine.py", Path(tmp.name) / "seen"
        script.write_text(ENGINE, encoding="utf-8")
        self.seen.touch()
        real = process.subprocess.Popen
        with mock.patch.object(process.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", ["--seen", str(self.seen), "--max-running", str(slots)])
        self.addCleanup(self.engine.close)
        self.vision = EngineVision({})
        self.addCleanup(self.vision.close)
        self.vision.attach(self.engine)
        service = Service(self.engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.http = serve(service, port=0)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def request(self, path, pictures, stream=False):
        """The pictures of a message, each named by a letter ("v": a video), in the form of each API."""
        if pictures == "v":
            video = "data:video/mp4;base64," + base64.b64encode(b"\0\0\0\x18ftypmp42").decode()
            return json.dumps({"model": "basalt", "stream": stream, "max_tokens": 1, "messages": [
                {"role": "user", "content": [{"type": "video_url", "video_url": {"url": video}}, {"type": "text", "text": "hi"}]}]}).encode()
        urls = [base64.b64encode(b"\x89PNG\r\n\x1a\n" + p.encode()).decode() for p in pictures]
        if path == "/v1/messages":
            parts = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": u}} for u in urls]
        elif path == "/v1/responses":
            parts = [{"type": "input_image", "image_url": "data:image/png;base64," + u} for u in urls]
        else:
            parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + u}} for u in urls]
        text = {"type": "input_text" if path == "/v1/responses" else "text", "text": "hi"}
        ask = {"input": [{"role": "user", "content": [*parts, text]}], "max_output_tokens": 1} if path == "/v1/responses" else \
            {"messages": [{"role": "user", "content": [*parts, text]}], "max_tokens": 1}
        return json.dumps({"model": "basalt", "stream": stream, **ask}).encode()

    def answered(self, path, pictures=""):
        req = urllib.request.Request(f"http://127.0.0.1:{self.http.server_address[1]}{path}", data=self.request(path, pictures),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)

    def leaves(self, path, stream, pictures="abcd"):
        """The client goes once the first picture is under way; how long the next request then waits for its answer."""
        data = self.request(path, pictures, stream)
        with socket.create_connection(("127.0.0.1", self.http.server_address[1]), timeout=5) as s:
            s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
            limit = time.monotonic() + 5
            while not self.seen.read_text() and time.monotonic() < limit:
                time.sleep(.01)
        left = time.monotonic()
        self.answered("/v1/chat/completions")
        return time.monotonic() - left

    def test_the_pictures_after_the_one_under_way_are_left_out(self):
        for path, stream, slots in (("/v1/chat/completions", True, 0), ("/v1/messages", False, 0), ("/v1/responses", True, 0),
                                    ("/v1/chat/completions", True, 2)):
            with self.subTest(path=path, slots=slots):
                self.start(slots)
                waited = self.leaves(path, stream)
                read = self.seen.read_text()
                self.assertLessEqual(len(read), 2, f"{read}: the engine read on for nobody")
                self.assertLess(waited, 1.4, "the next request waited for the pictures of the one before")
                self.assertTrue(self.engine.alive())
                self.answered(path, "abcd")              # asked again: what was read is not read twice
                self.assertEqual(sorted(self.seen.read_text()), list("abcd"))

    def test_a_video_stops_between_two_groups(self):
        self.start(0)
        waited = self.leaves("/v1/chat/completions", True, "v")
        self.assertLessEqual(len(self.seen.read_text()), 2, "the engine read on for nobody")
        self.assertLess(waited, 1.4, "the next request waited for the video of the one before")
        self.assertEqual([p.name for p in self.vision.dir.iterdir() if p.suffix in (".vid", ".part")], [])
        before = len(self.seen.read_text())
        self.answered("/v1/chat/completions", "v")       # asked again, it is read whole
        self.assertEqual(len(self.seen.read_text()), before + 4)


if __name__ == "__main__":
    unittest.main()
