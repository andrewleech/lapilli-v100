"""(Lapilli, v0.18) Another program takes the cards: POST /pause {"unload": true}, or POST /sleep for every model, until POST /wake.
Until v0.17 only the chat models left them: "unloaded" was answered while the image server, or the ear of the voice, went on holding a
card. The real router and its HTTP server, with stand-ins run as real processes: sd-server's (fixtures/fake_sd_server.py), the voice's
(fixtures/voice)."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.images as images_mod
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.images import Images, ImagesConfig, check
from serve.images_cards import give_cards
from serve.router import Router
from serve.service import Service
from serve.tests.test_images import FAKE, QWEN, free_port, models_dir
from serve.tests.test_sleep_control import ControlledEngine
from serve.tests.voice_fakes import a_voice, sound
from serve.util.text import ByteTokenizer


class Given(unittest.TestCase):
    """One chat model on card 0, the images on card 0 too, the voice on what is free: card 1."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (("FAKE_SD_LOG", str(root / "fake.jsonl")),):
            p = mock.patch.dict(os.environ, {name: value})
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(images_mod, "card_compute_cap", return_value="7.0")
        p.start()
        self.addCleanup(p.stop)
        tok = ByteTokenizer()
        self.engine = ControlledEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(QWEN), model_name="chat")
        self.svc.gpu_indices = [0]
        self.svc._sleep_fits = lambda *a, **k: None
        self.engine.unload = self.unload                     # as the real one: its process ends
        self.router = Router([self.svc])
        self.images = self.router.images = Images(
            ImagesConfig(server=[getattr(sys, "_base_executable", sys.executable), str(FAKE)], models=str(models_dir(root)), card=0,
                         port=free_port(), log=str(root / "sd.log")), self.router)
        self.addCleanup(self.images.close)
        self.voice = self.router.voice = a_voice(self, root / "voice", self.router)
        self.voice.change({"on": True})
        give_cards(self.router, self.svc)                    # as serve/server.py does for each model
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.router.stop)

    def unload(self):
        self.engine.closes += 1
        self.engine.up = False

    def post(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            conn.request("POST", path, body=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            self.retry_after = r.getheader("Retry-After")
            return r.status, json.loads(r.read())
        finally:
            conn.close()

    def pause(self):
        """What POST /pause with "unload" answers."""
        code, body = self.post("/pause", {"unload": True})
        self.assertEqual((code, body["status"]), (200, "paused"))
        return body["unload"]

    def image(self):
        return self.images.submit(check({"prompt": "a fox"}))

    def made(self, job):
        self.assertTrue(self.images.wait(job, 60), job.view(with_images=False))
        return job

    def ear(self):
        """The ear that hears the next sentence, and where it runs."""
        self.assertEqual(self.voice.hear(sound(1.0, 500), "fr")["text"], "1.0 s fr.")
        return self.voice.ear_now[1].where

    def until(self, what, seconds=30):
        end = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.02)


class Images_(Given):
    def test_the_image_server_leaves_its_card(self):
        self.assertEqual(self.made(self.image()).state, "completed")
        self.assertTrue(self.images._alive())
        self.assertFalse(self.engine.alive())                # the images took the card from the chat model
        proc = self.images.lanes[0].proc
        self.assertEqual(self.pause(), "unloaded")           # no chat model was loaded: the image server is what left
        self.assertIsNotNone(proc.poll())
        self.assertEqual(self.pause(), "not loaded")         # nothing of ours is there any more

    def test_an_image_being_made_is_finished_first(self):
        job = self.image()
        self.until(lambda: job.state == "generating")
        self.assertEqual(self.pause(), "busy")               # asked again later, as for a chat request that runs
        self.assertTrue(self.images._alive())
        self.assertEqual(self.made(job).state, "completed")
        self.until(lambda: self.router.running == 0)
        self.assertEqual(self.pause(), "unloaded")
        self.assertFalse(self.images._alive())

    def test_an_image_asked_for_while_paused_starts_nothing(self):
        self.assertEqual(self.pause(), "unloaded")           # the chat model
        job = self.made(self.image())
        self.assertEqual((job.state, job.error), ("failed", "the server is paused; POST /wake to serve requests again"))
        self.assertFalse(self.images._alive())
        self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))
        self.assertEqual(self.made(self.image()).state, "completed")

    def test_openais_route_refuses_one_as_a_chat_request(self):
        """docs/running.md: the same 503, which says when to ask again. It was a 500."""
        self.pause()
        refused = (503, {"error": {"type": "server_error", "message": "the server is paused; POST /wake to serve requests again"}})
        for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/v1/images/generations", {"prompt": "a fox"})):
            with self.subTest(path):
                self.assertEqual((self.post(path, body), self.retry_after), (refused, "5"))
        self.post("/wake")
        code, body = self.post("/v1/images/generations", {"prompt": "a fox"})
        self.assertEqual((code, len(body["data"])), (200, 1))

    def test_a_pause_alone_keeps_the_cards(self):
        self.made(self.image())
        self.assertEqual(self.post("/pause"), (200, {"status": "paused"}))
        self.assertTrue(self.images._alive())

    def test_an_image_server_that_will_not_end(self):
        self.made(self.image())
        with mock.patch.object(self.images, "stop", side_effect=subprocess.TimeoutExpired("sd-server", 10)):
            self.assertEqual(self.pause(), "busy")
        self.assertTrue(self.router.paused)                  # the pause stands, and the next one tries again
        self.assertEqual(self.pause(), "unloaded")
        self.assertFalse(self.images._alive())


class Voice_(Given):
    def test_the_ear_leaves_its_card_until_the_wake(self):
        self.assertEqual(self.ear(), "card:1")
        proc = self.voice.ear_now[2]
        self.assertEqual(self.pause(), "unloaded")
        self.assertFalse(proc.alive())
        self.assertEqual(self.ear(), "cpu")                  # a sentence said meanwhile is heard, by the processor
        p = self.voice.state()["places"]["ear"]
        self.assertEqual((p["where"], p["extra"]), ("cpu", {"given": True}))
        self.assertEqual(self.pause(), "not loaded")         # the processor's stays
        self.assertTrue(self.voice.ear_now[2].alive())
        self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))
        self.assertEqual(self.ear(), "card:1")

    def test_a_voice_of_a_card_gives_way_to_the_processors(self):
        self.voice.change({"language": "fr", "voice": {"fr": "qwen3:ryan"}})
        b"".join(self.voice.say("un", "fr"))
        proc = self.voice.mouths["*", "qwen3"][2]
        self.assertEqual(self.voice.mouths["*", "qwen3"][1].where, "card:1")
        self.assertEqual(self.pause(), "unloaded")
        self.assertFalse(proc.alive())
        b"".join(self.voice.say("un", "fr"))                 # the conversation is not silent
        self.assertEqual([(k, m[1].where) for k, m in self.voice.mouths.items()], [(("fr", "pocket:estelle"), "cpu")])
        p = self.voice.state()["places"]["voice"]["fr"]
        self.assertEqual((p["where"], p["extra"]), ("cpu", {"voice": "pocket:estelle", "instead_of": "qwen3:ryan", "refused": "given"}))
        self.post("/wake")
        b"".join(self.voice.say("un", "fr"))
        self.assertEqual(self.voice.mouths["*", "qwen3"][1].where, "card:1")

    def test_a_card_set_for_the_ear_is_given_too(self):
        self.voice.change({"ear_place": "card:1"})
        self.assertEqual(self.ear(), "card:1")
        self.assertEqual(self.pause(), "unloaded")
        self.assertEqual(self.ear(), "cpu")
        self.voice.change({"ear": "cohere"})                 # a setting changed meanwhile: the card kept is still one of the machine's
        self.assertEqual(self.voice.settings["ear_place"], "card:1")
        self.assertEqual(self.ear(), "cpu")
        self.post("/wake")
        self.assertEqual(self.ear(), "card:1")

    def test_the_sleep_of_every_model(self):
        self.assertEqual(self.ear(), "card:1")
        proc = self.voice.ear_now[2]
        self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.assertFalse(proc.alive())
        self.assertEqual(self.ear(), "cpu")
        self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))
        self.assertEqual(self.ear(), "card:1")

    def test_a_sleep_is_not_confirmed_while_a_card_is_held(self):
        """200 "asleep" tells the program that takes the cards that they are free: not while the image server has one. Asked again,
        it is tried again."""
        self.made(self.image())
        self.assertEqual(self.post("/v1/load")[0], 200)
        self.images.lanes[0].start()                         # as if it had not ended for the load
        with mock.patch.object(self.images, "stop", side_effect=subprocess.TimeoutExpired("sd-server", 10)):
            code, body = self.post("/sleep")
        self.assertEqual((code, body["status"], self.images._alive()), (409, "busy", True))
        self.assertIn("still holds a card", body["reason"])
        self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.assertFalse(self.images._alive())
        self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))

    def test_the_sleep_of_one_model_gives_nothing_away(self):
        self.assertEqual(self.ear(), "card:1")
        self.assertEqual(self.post("/sleep", {"model": "chat"}), (200, {"status": "asleep"}))
        self.assertTrue(self.voice.ear_now[2].alive())
        self.assertEqual(self.ear(), "card:1")

    def test_a_refused_sleep_gives_nothing_away(self):
        self.assertEqual(self.ear(), "card:1")
        turn = self.router.join(self.svc)
        try:
            self.assertEqual(self.post("/sleep")[0], 409)
            self.assertEqual(self.pause(), "busy")
        finally:
            self.router.leave(turn)
        self.assertTrue(self.voice.ear_now[2].alive())


if __name__ == "__main__":
    unittest.main()
