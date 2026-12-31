"""(Lapilli) The page's Engine settings: the kept file, the start's order (command line, page, default), the queued change
applied by restarting the engine (and undone when the new settings cannot start), and the HTTP routes."""
import json
import shutil
import subprocess
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine import settings as page
from serve.engine.errors import EngineStartError, EngineStuck
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.service_turn import ServiceTurn
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class SpawnEngine(ProcessEngine):
    """A loaded engine whose restarts read the context from their spawn arguments; one above `fits` does not start."""
    takes_text = False

    def __init__(self, tok, args, fits=65536):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.spawn = ("engine", list(args), None, None, None)
        self.fits = fits
        self.info, self.last, self.progress = {}, {}, None
        self.loaded_now, self.unloaded = True, False
        self.max_context = page.context_of(args) or 8192
        self.starts = []                                   # the spawn arguments of each start

    def alive(self):
        return self.loaded_now

    def exit_code(self):
        return None

    def restart(self, tries=None):
        args = self.spawn[1]
        n = page.context_of(args) or 8192
        self.starts.append(list(args))
        if n > self.fits:
            self.loaded_now = False
            raise EngineStartError(f"not enough free device memory for a context of {n} tokens")
        self.max_context, self.loaded_now, self.unloaded = n, True, False

    def close(self):
        self.loaded_now = False

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class KeptFile(unittest.TestCase):
    def test_round_trip_and_broken_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            self.assertEqual(page.load(p), {})                          # none yet
            page.save(p, {"max_context": 131072, "vision": "off", "other": 1})
            self.assertEqual(page.load(p), {"max_context": 131072, "vision": "off"})
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(page.load(p), {})                          # a broken file is ignored
            p.write_text(json.dumps({"max_context": True, "vision": "maybe"}), encoding="utf-8")
            self.assertEqual(page.load(p), {})                          # values it does not know are dropped

    def test_choices_and_checks(self):
        self.assertEqual(page.context_choices(65536), [4096, 8192, 16384, 32768, 65536])
        self.assertEqual(page.context_choices(40960)[-2:], [32768, 40960])   # the model's own length, not a power of two
        self.assertEqual(page.context_choices(1048576)[-1], 1048576)
        self.assertEqual(page.default_context(1048576), 65536)
        self.assertEqual(page.default_context(16384), 16384)
        self.assertEqual(page.check_context(65536, 65536), 65536)
        for bad in (2048, 131072, "8192", True, 8192.0):
            with self.assertRaises(ValueError):
                page.check_context(bad, 65536)

    def test_argument_rewrites(self):
        a = ["--model", "m.basalt", "--max-context", "32768", "--kv", "int8"]
        self.assertEqual(page.with_context(a, 8192), ["--model", "m.basalt", "--max-context", "8192", "--kv", "int8"])
        self.assertEqual(page.with_context(["--model", "m"], 8192), ["--model", "m", "--max-context", "8192"])
        self.assertEqual(page.with_context(["--max-context=4096"], 8192), ["--max-context=8192"])
        self.assertEqual(page.with_context(["--max-context", "1", "--max-context", "2"], 9), ["--max-context", "1", "--max-context", "9"])
        self.assertEqual(page.with_vision(["--model", "m", "--vision"], False), ["--model", "m"])
        self.assertEqual(page.with_vision(["--model", "m"], True), ["--model", "m", "--vision"])
        self.assertEqual(page.with_vision(["--vision", "--model", "m"], True), ["--model", "m", "--vision"])
        self.assertEqual(page.context_of(["--max-context", "4096", "--max-context=8192"]), 8192)
        self.assertIsNone(page.context_of(["--model", "m"]))


class StartsWithImages(unittest.TestCase):
    """page_settings_for: image input starts on when the model file carries an encoder, wherever the file keeps it."""

    def start(self, sections, kv, kept=None, given=None):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            if kept is not None:
                page.save(Path(d) / page.FILE, kept)
            mf = types.SimpleNamespace(read=lambda name: json.dumps({"gguf_kv": kv}), sections=dict.fromkeys(sections, (0, 1)))
            a = types.SimpleNamespace(model="m.basalt", vision=given)
            with mock.patch("serve.engine.modelfile.ModelFile", return_value=mf), \
                    mock.patch("serve.engine.modelfile.cache_dir", return_value=Path(d)):
                mode, ps = server.page_settings_for(a, [], [])
            return mode, ps["vision_available"], ps["vision_source"]

    def test_an_encoder_in_its_own_section(self):
        kv = {"general.architecture": "qwen35"}
        self.assertEqual(self.start(["gguf", "vision/mmproj"], kv), ("dynamic", True, "default"))
        self.assertEqual(self.start(["gguf"], kv), ("off", False, "default"))

    def test_an_encoder_kept_with_the_text_tensors(self):
        kv = {"general.architecture": "mistral5", "mistral5.vision.block_count": 30}
        self.assertEqual(self.start(["gguf"], kv), ("dynamic", True, "default"))
        self.assertEqual(self.start(["gguf"], kv, kept={"vision": "off"}), ("off", True, "page"))
        self.assertEqual(self.start(["gguf"], kv, given="off"), ("off", True, "command line"))
        self.assertEqual(self.start(["gguf"], {"general.architecture": "mistral5"}), ("off", False, "default"))


class Applied(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.engine = SpawnEngine(tok, ["--model", "m.basalt", "--max-context", "32768", "--vision"])
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.page_settings = {"path": str(Path(self.dir.name) / page.FILE), "native_context": 65536,
                                  "context_source": "default", "vision_source": "default", "vision_available": True}
        from serve.engine.vision import EngineVision
        self.svc.vision = EngineVision({"mode": "dynamic", "gpu": True})
        self.svc.vision.attach(self.engine)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.svc.vision is not None:
            self.svc.vision.close()                                     # its work folder goes with it
        self.dir.cleanup()

    def wait_state(self, *done, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.svc.engine_settings()["state"]
            if st.get("status") in done:
                return st
            time.sleep(0.02)
        self.fail(f"state still {self.svc.engine_settings()['state']}")

    def request(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=data, headers=h, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_get_tells_what_runs_and_what_the_page_may_offer(self):
        code, body = self.request("/api/engine-settings")
        self.assertEqual(code, 200)
        self.assertTrue(body["supported"])
        self.assertEqual(body["context"]["value"], 32768)
        self.assertEqual(body["context"]["model_max"], 65536)
        self.assertEqual(body["context"]["choices"], [4096, 8192, 16384, 32768, 65536])
        self.assertEqual(body["vision"], {"value": "on", "available": True, "source": "default"})

    def test_a_new_context_restarts_the_engine_and_is_kept(self):
        code, body = self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual((code, body["status"]), (202, "pending"))
        st = self.wait_state("ok", "failed")
        self.assertEqual(st["status"], "ok")
        self.assertEqual(self.engine.max_context, 65536)
        self.assertEqual(page.context_of(self.engine.starts[-1]), 65536)
        self.assertIn("--vision", self.engine.starts[-1])              # the image input unchanged
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"max_context": 65536})
        self.assertEqual(self.svc.engine_settings()["context"]["source"], "page")

    def test_vision_off_then_on(self):
        self.request("/api/engine-settings", {"vision": "off"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertIsNone(self.svc.vision)
        self.assertNotIn("--vision", self.engine.starts[-1])
        self.request("/api/engine-settings", {"vision": "on"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertIsNotNone(self.svc.vision)
        self.assertIn("--vision", self.engine.starts[-1])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"vision": "on"})

    def test_an_image_input_that_does_not_start_leaves_no_folder(self):
        self.request("/api/engine-settings", {"vision": "off"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        made, start = [], self.engine.restart

        def folder(exe=None):
            made.append(Path(tempfile.mkdtemp(dir=self.dir.name)))
            return made[-1]

        def restart(tries=None):
            if "--vision" in self.engine.spawn[1]:
                raise EngineStartError("no room for the image input")
            start(tries)
        self.engine.restart = restart
        with mock.patch("serve.engine.vision._vision_dir", folder):
            self.request("/api/engine-settings", {"vision": "on"})
            st = self.wait_state("failed", "ok")
        self.assertEqual((st["status"], st["restored"]), ("failed", True))
        self.assertIsNone(self.svc.vision)
        self.assertEqual([p.exists() for p in made], [False])           # the encoder that never served took its folder along

    def test_an_image_input_without_room_for_its_folder(self):
        """(v0.19) The temporary folder's disk is full: the change stayed at "applying" for good, and no request was answered any more."""
        self.request("/api/engine-settings", {"vision": "off"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        for loaded in (True, False):
            with self.subTest(loaded=loaded):
                if not loaded:
                    self.svc.unload()
                with mock.patch("serve.engine.vision._vision_dir", side_effect=OSError(28, "No space left on device")):
                    self.request("/api/engine-settings", {"vision": "on"})
                    st = self.wait_state("failed", "ok")
                self.assertEqual((st["status"], st["restored"], "No space left" in st["error"]), ("failed", True, True))
                self.assertEqual((self.svc.vision, "--vision" in self.engine.spawn[1], self.svc.loaded()), (None, False, loaded))
                self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})[0], 200)

    def test_a_context_that_does_not_start_goes_back(self):
        self.engine.fits = 32768
        self.request("/api/engine-settings", {"context": 65536})
        st = self.wait_state("failed", "ok")
        self.assertEqual(st["status"], "failed")
        self.assertIn("not enough free device memory", st["error"])
        self.assertIs(st["restored"], True)
        self.assertNotIn("restore_error", st)
        self.assertEqual(self.engine.max_context, 32768)                # running again with what ran before
        self.assertEqual(page.context_of(self.engine.spawn[1]), 32768)
        self.assertEqual(page.load(self.svc.page_settings["path"]), {})  # nothing kept

    def test_when_the_previous_settings_fail_too_the_state_says_so(self):
        self.engine.fits = 16384                                        # neither 65,536 nor the 32,768 it ran with
        self.request("/api/engine-settings", {"context": 65536})
        st = self.wait_state("failed", "ok")
        self.assertEqual(st["status"], "failed")
        self.assertIs(st["restored"], False)
        self.assertIn("65536", st["error"])
        self.assertIn("32768", st["restore_error"])
        self.assertEqual(page.context_of(self.engine.spawn[1]), 32768)  # the previous arguments kept for the next try
        self.assertEqual(page.load(self.svc.page_settings["path"]), {})

    def test_an_engine_that_does_not_end_fails_the_change_and_holds_no_request(self):
        """Stuck in the driver, it was still there after a minute: that ended the settings' thread, and every request waited for the change."""
        stuck, unload = EngineStuck("the engine is still releasing GPU/RAM; retry unloading after it exits"), self.engine.unload
        self.engine.unload = mock.Mock(side_effect=stuck)
        self.request("/api/engine-settings", {"context": 16384})
        st = self.wait_state("ok", "failed")
        self.assertEqual((st["status"], st["error"], st["restored"]), ("failed", str(stuck), True))
        self.engine.unload = unload
        code, _ = self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})
        self.assertEqual((code, self.svc.settings_queued), (200, None))
        self.assertEqual((page.context_of(self.engine.spawn[1]), page.load(self.svc.page_settings["path"])), (32768, {}))

    def test_a_parked_model_is_ended_and_the_next_request_loads_it(self):
        """The model cache keeps it in RAM and another model has its cards: a restart there would put two models on them. Its process,
        which has the settings of before, ends without its GPU memory back (discard)."""
        ended = []

        def nap(**_):
            self.engine.asleep = True

        def end(how):
            ended.append(how)
            self.engine.asleep, self.engine.loaded_now, self.engine.unloaded = False, False, True
        self.engine.can_sleep, self.engine.sleep = lambda: True, nap
        self.engine.discard, self.engine.unload = lambda: end("discard"), lambda: end("unload")
        self.assertEqual(self.svc.park(lambda: None), "asleep")
        self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual((ended, self.engine.starts, self.engine.alive()), (["discard"], [], False))
        self.svc.load()                                                 # its next request
        self.assertEqual((self.engine.max_context, len(self.engine.starts)), (65536, 1))
        self.assertEqual(self.svc.sleep(), "asleep")                    # by itself (--idle-sleep): its cards are its own
        self.request("/api/engine-settings", {"context": 32768})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual((ended[1:], self.engine.max_context, len(self.engine.starts)), (["unload"], 32768, 2))

    def test_a_model_held_by_post_sleep_is_left_alone_until_the_wake(self):
        """Its cards are another program's: ending the engine there first asks the driver for its GPU memory back."""
        self.engine.asleep = self.svc.external_sleep = True             # what POST /sleep leaves
        code, body = self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual((code, body), (202, {"status": "pending", "context": 65536, "waiting_for": "wake"}))
        time.sleep(0.5)
        st = self.request("/api/engine-settings")[1]["state"]           # the page says it: nothing restarts before POST /wake
        self.assertEqual((self.engine.alive(), st["status"], st.get("waiting_for")), (True, "pending", "wake"))
        self.engine.asleep = self.svc.external_sleep = False            # POST /wake
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(self.engine.max_context, 65536)

    def test_refusals(self):
        code, body = self.request("/api/engine-settings", {"context": 1024})
        self.assertEqual(code, 400)
        self.assertIn("at least", body["error"]["message"])
        code, _ = self.request("/api/engine-settings", {"context": 131072})
        self.assertEqual(code, 400)                                     # longer than the model reads
        code, _ = self.request("/api/engine-settings", {"context": 8192}, headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)                                     # only from the server's own page
        self.svc.page_settings["context_source"] = "command line"
        code, body = self.request("/api/engine-settings", {"context": 8192})
        self.assertEqual(code, 400)
        self.assertIn("command line", body["error"]["message"])
        self.svc.page_settings["vision_available"] = False
        self.svc.page_settings["vision_source"] = "default"
        code, body = self.request("/api/engine-settings", {"vision": "on"})
        self.assertEqual(code, 400)
        code, _ = self.request("/api/engine-settings", {})
        self.assertEqual(code, 400)


class HeldEngine(SpawnEngine):
    """(v0.16) A response that goes on until the test ends it."""

    def __init__(self, tok, args):
        super().__init__(tok, args)
        self.writing, self.ends = threading.Event(), threading.Event()

    def generate(self, *args, **kwargs):
        self.writing.set()
        if not self.ends.wait(10):
            raise AssertionError("the test never let the response end")
        yield from super().generate(*args, **kwargs)


class Waits(unittest.TestCase):
    """(v0.16) What a queued change waits for, in the POST's answer and in the GET's state: "response" while one is written (the
    page says "Waiting for the current response to finish…"); nothing when none is, the restart starting at once (the page says
    the restart). Seen through the real window: "Waiting for the current response to finish…" with no response to wait for."""
    request, wait_state = Applied.request, Applied.wait_state

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.engine = HeldEngine(tok, ["--model", "m.basalt", "--max-context", "32768"])
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.page_settings = {"path": str(Path(self.dir.name) / page.FILE), "native_context": 65536,
                                  "context_source": "default", "vision_source": "default", "vision_available": False}
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.engine.ends.set()                                          # a response still held ends
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def test_at_rest_nothing_is_waited_for(self):
        self.engine.ends.set()
        code, body = self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual((code, body), (202, {"status": "pending", "context": 65536}))
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        st = self.request("/api/engine-settings")[1]["state"]
        self.assertEqual((st["status"], "waiting_for" in st), ("ok", False))

    def test_while_a_response_is_written_the_change_waits_for_it(self):
        got = {}
        chat = threading.Thread(target=lambda: got.update(answer=self.request(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})))
        chat.start()
        self.assertTrue(self.engine.writing.wait(10))
        code, body = self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual((code, body), (202, {"status": "pending", "context": 65536, "waiting_for": "response"}))
        st = self.request("/api/engine-settings")[1]["state"]
        self.assertEqual((st["status"], st.get("waiting_for"), st["context"]), ("pending", "response", 65536))
        self.assertEqual(self.engine.starts, [])                        # nothing restarts while it is written
        self.engine.ends.set()
        chat.join(10)
        self.assertEqual(got["answer"][0], 200)
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        st = self.request("/api/engine-settings")[1]["state"]
        self.assertEqual((st["status"], "waiting_for" in st), ("ok", False))
        self.assertEqual(self.engine.max_context, 65536)

    def test_two_changes_that_wait_for_the_same_response_are_both_applied(self):
        """(v0.18) From two devices, or from a program that sends them one by one: each was answered 202, and the second put the first
        away without a word."""
        self.svc.page_settings["drafts_window"] = 4
        chat = threading.Thread(target=lambda: self.request(
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}))
        chat.start()
        self.assertTrue(self.engine.writing.wait(10))
        self.assertEqual(self.request("/api/engine-settings", {"context": 16384})[0], 202)
        self.assertEqual(self.request("/api/engine-settings", {"drafts": "off"})[0], 202)
        code, body = self.request("/api/engine-settings", {"context": 65536})                # the same setting again: the last one
        self.assertEqual((code, body), (202, {"status": "pending", "context": 65536, "drafts": "off", "waiting_for": "response"}))
        self.engine.ends.set()
        chat.join(10)
        st = self.wait_state("ok", "failed")
        self.assertEqual((st["status"], st["context"], st["drafts"]), ("ok", 65536, "off"))
        self.assertEqual((page.context_of(self.engine.spawn[1]), page.spec_of(self.engine.spawn[1])), (65536, 0))
        self.assertEqual(len(self.engine.starts), 1)                    # one restart for both
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"max_context": 65536, "drafts": "off"})

    def test_a_change_that_waits_behind_a_restart_is_kept_by_the_next_one(self):
        """(v0.18) Sent during the restart for a first change, it waits while something else has the engine's turn (an image, a load): the
        state is then the first one's, "ok", and a third change put the second away."""
        self.svc.page_settings["drafts_window"] = 4
        self.engine.ends.set()
        begun, ends, restart = threading.Event(), threading.Event(), self.engine.restart
        self.engine.restart = lambda tries=None: (begun.set(), ends.wait(10), restart(tries))
        self.request("/api/engine-settings", {"context": 16384})
        self.assertTrue(begun.wait(10))
        self.assertEqual(self.request("/api/engine-settings", {"drafts": "off"})[1]["status"], "pending")
        other = threading.Thread(target=self.svc.fifo.acquire, kwargs={"place": (-1, 0)})
        other.start()
        while not self.svc.fifo._line:                                  # it is in line for the turn, before the second change
            time.sleep(0.01)
        ends.set()
        other.join(10)
        self.assertEqual((self.wait_state("ok")["context"], self.engine.max_context), (16384, 16384))       # and the second waits
        code, body = self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual((code, body["context"], body.get("drafts")), (202, 65536, "off"))
        self.svc.fifo.release()
        deadline = time.time() + 10
        while self.svc.settings_queued is not None and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual((page.context_of(self.engine.spawn[1]), page.spec_of(self.engine.spawn[1])), (65536, 0))
        self.assertEqual(len(self.engine.starts), 2)

    def test_a_change_that_failed_is_not_asked_again_by_the_next_one(self):
        """(v0.18) Sent during its restart, the next one is applied alone."""
        self.svc.page_settings["drafts_window"] = 4
        self.engine.fits = 16384                                        # neither the new context nor the one that runs starts again
        self.engine.ends.set()
        begun, ends, restart = threading.Event(), threading.Event(), self.engine.restart
        self.engine.restart = lambda tries=None: (begun.set(), ends.wait(10), restart(tries))
        self.request("/api/engine-settings", {"context": 65536})
        self.assertTrue(begun.wait(10))
        self.engine.fits = 32768
        code, body = self.request("/api/engine-settings", {"drafts": "off"})
        self.assertEqual((code, body["status"], "context" in body), (202, "pending", False))
        ends.set()
        deadline = time.time() + 10
        while self.svc.settings_queued is not None and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual((page.context_of(self.engine.spawn[1]), page.spec_of(self.engine.spawn[1])), (32768, 0))
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WaitSaid(unittest.TestCase):
    """(v0.18) The page's words for what a queued change waits for: its own attenteMoteur(), run in node on the server's states. A
    model put to sleep by POST /sleep said "Restarting the engine…" until POST /wake, with nothing restarting."""
    HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, langue, etats] = process.argv.slice(-3);
const doc = {documentElement: {}, getElementById: () => null, querySelectorAll: () => [], querySelector: () => null};
const c = vm.createContext({document: doc, location: {hash: "", pathname: "/", search: ""}, history: {replaceState() {}},
  localStorage: {getItem: () => langue, setItem() {}}, console});
vm.runInContext(fs.readFileSync(path.join(web, "lapilli-langue.js"), "utf8"), c);
vm.runInContext(fs.readFileSync(path.join(web, "lapilli-refus.js"), "utf8"), c);
c.etats = JSON.parse(etats);
console.log(vm.runInContext("JSON.stringify(etats.map(attenteMoteur))", c).replace(/\u00a0/g, " "));
"""

    def said(self, lang: str, *states) -> list:
        web = Path(__file__).resolve().parents[1] / "web"
        r = subprocess.run([shutil.which("node"), "-e", self.HARNESS, "--", str(web), lang, json.dumps(states)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout)

    def test_a_pause_is_said_as_a_pause(self):
        svc = types.SimpleNamespace(external_sleep=True)
        svc._settings_engines = lambda: [svc]
        held = {"status": "pending", **ServiceTurn._settings_waiting(svc)}
        self.assertEqual(self.said("en", held), ["This server is paused: this will be applied when you resume it, in Models."])
        self.assertEqual(self.said("fr", held), ["Ce serveur est en pause : ce sera appliqué quand tu le reprendras, dans Modèles."])

    def test_a_response_then_the_restart(self):
        states = [{"status": "pending", "waiting_for": "response"}, {"status": "pending"}, {"status": "applying"}, {"status": "ok"}, {}]
        self.assertEqual(self.said("en", *states), ["Waiting for the current response to finish…", "", "", "", ""])
        self.assertEqual(self.said("fr", *states), ["En attente de la fin de la réponse en cours…", "", "", "", ""])


class EveryEngine(unittest.TestCase):
    """(v0.18) --gpu-mode pool, a model on two engines, one a card: what the page sets reaches both. Only the first had it, and half the
    requests went on with the context, the image input and the answer defaults of before until the server started again."""
    request, wait_state = Applied.request, Applied.wait_state

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.engines = [HeldEngine(tok, ["--model", "m.basalt", "--max-context", "32768", "--gpu", str(i)]) for i in (0, 1)]
        kept = {"path": str(Path(self.dir.name) / page.FILE), "native_context": 65536,
                "context_source": "default", "vision_source": "default", "vision_available": True}
        self.svcs = [Service(e, tok, ChatTemplate.from_file(TEMPLATE)) for e in self.engines]
        for card, s in enumerate(self.svcs):
            s.gpu_index, s.gpu_indices = card, [card]
            s.page_settings = kept                                      # one object, as replica_configs leaves it
        self.svc, other = self.svcs
        other.share_model_state(self.svc)
        self.httpd = serve(Router([self.svc], pools={self.svc: self.svcs}), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        for e in self.engines:
            e.ends.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        for s in self.svcs:
            if s.vision is not None:
                s.vision.close()
        self.dir.cleanup()

    def contexts(self):
        return [e.max_context for e in self.engines]

    def test_a_new_context_reaches_both(self):
        self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(self.contexts(), [65536, 65536])
        self.assertEqual([e.starts[-1][-2:] for e in self.engines], [["--gpu", "0"], ["--gpu", "1"]])   # each on its own card
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"max_context": 65536})
        self.assertEqual([s.settings_queued for s in self.svcs], [None, None])
        for e in self.engines:
            e.ends.set()
        self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})[0], 200)

    def test_the_image_input_reaches_both(self):
        for state in ("on", "off"):
            self.request("/api/engine-settings", {"vision": state})
            self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
            self.assertEqual([(s.vision is not None, "--vision" in e.starts[-1]) for s, e in zip(self.svcs, self.engines)],
                             [(state == "on",) * 2] * 2)
            self.assertIsNot(self.svcs[0].vision, self.svcs[1].vision) if state == "on" else None

    def test_one_that_does_not_start_puts_both_back(self):
        self.engines[1].fits = 32768                                    # another program holds a part of its card
        self.request("/api/engine-settings", {"context": 65536})
        st = self.wait_state("failed", "ok")
        self.assertEqual((st["status"], st["restored"]), ("failed", True))
        self.assertIn("65536", st["error"])
        self.assertEqual((self.contexts(), [e.alive() for e in self.engines]), ([32768, 32768], [True, True]))
        self.assertEqual([page.context_of(e.spawn[1]) for e in self.engines], [32768, 32768])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {})

    def test_one_that_is_not_loaded_takes_it_at_its_next_load(self):
        self.svcs[1].unload()
        self.request("/api/engine-settings", {"context": 65536})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual((self.engines[0].max_context, self.engines[1].alive(), self.engines[1].starts), (65536, False, []))
        self.svcs[1].load()
        self.assertEqual(self.contexts(), [65536, 65536])

    def test_a_response_on_either_holds_the_change(self):
        """And the requests that come meanwhile wait for the new engines, whichever card they are given."""
        got = []

        def chat():
            got.append(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})[0])
        for busy in self.engines:
            busy.fresh = threading.Thread(target=chat)
            busy.fresh.start()
        self.assertTrue(all(e.writing.wait(10) for e in self.engines))  # one response on each card
        self.engines[0].ends.set()                                      # the first ends: the second still writes
        self.engines[0].fresh.join(0.5)
        self.assertEqual(self.request("/api/engine-settings", {"context": 65536})[1].get("waiting_for"), "response")
        late = [threading.Thread(target=chat) for _ in range(2)]
        for x in late:
            x.start()
        time.sleep(0.4)
        self.assertEqual(([e.starts for e in self.engines], len(got)), ([[], []], 1))
        self.engines[1].ends.set()
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        for x in (*late, *(e.fresh for e in self.engines)):
            x.join(10)
        self.assertEqual((got, self.contexts()), ([200] * 4, [65536, 65536]))

    def test_the_answer_defaults_reach_both(self):
        code, _ = self.request("/api/engine-settings", {"defaults": {"temperature": 0.3, "reasoning_effort": "low"}})
        self.assertEqual(code, 200)
        self.assertEqual([(s.sampling_defaults.get("temperature"), s.reasoning_effort) for s in self.svcs], [(0.3, "low")] * 2)
        self.request("/api/engine-settings", {"defaults": {"temperature": None}})
        self.assertEqual([s.sampling_defaults.get("temperature") for s in self.svcs], [None, None])


if __name__ == "__main__":
    unittest.main()
