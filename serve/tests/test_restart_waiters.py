"""Requests waiting for the engine's control lines while it restarts: they go on with the new engine or end with a
503, never hang. The fake engine of test_parallel runs behind the real ProcessEngine and Service."""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.api.lora import Adapters
from serve.engine import settings as page
from serve.tests import test_parallel

REAL_POPEN = subprocess.Popen
LONG = "ok, " + "la " * 15 + "done."                            # the fake engine's answer to LONGREPLY

class RestartWaiters(unittest.TestCase):
    # the fake-engine helpers of test_parallel (its module, not its class, is imported: no duplicate tests)
    chat = test_parallel.ParallelService.chat
    _start, tearDown = test_parallel.ParallelService.start, test_parallel.ParallelService.tearDown

    def start(self, slots, fit=None):
        """The fake engine, and it stays the engine for the restarts that follow (Popen is patched for the test)."""
        real = REAL_POPEN
        self._start(slots, fit=fit)
        script = Path(self.tmp.name) / "fake_engine.py"
        patch = mock.patch.object(subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)

    def post(self, text, out, i):
        try:
            out[i] = ("ok", self.chat(text)["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            out[i] = ("http", e.code, json.loads(e.read().decode())["error"]["message"])
        except Exception as e:      # noqa: BLE001 - reported by the assertions
            out[i] = ("exc", repr(e))

    def waiters(self, n):
        """n requests that wait for the control lines: the test holds them (as a prompt read would)."""
        assert self.engine.ctl.acquire(timeout=5)
        out, threads = {}, []
        for i in range(n):
            th = threading.Thread(target=self.post, args=(f"question {i}", out, i))
            th.start()
            threads.append(th)
        deadline = time.time() + 20
        while self.engine.waiting < n and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.engine.waiting, n)
        return out, threads

    def joined(self, threads, within=60):
        end = time.monotonic() + within
        for th in threads:
            th.join(max(0, end - time.monotonic()))
        self.assertFalse([th for th in threads if th.is_alive()], "a waiter hung")

    def clean(self):
        e = self.engine
        self.assertEqual((e.waiting, e.wait_lens), (0, []))
        self.assertFalse(e.ctl.locked())

    def kill(self):
        self.engine.proc.kill()
        self.engine.proc.wait(timeout=10)

    def go_on(self, slots):
        self.start(slots)
        e = self.engine
        cv, ctl, old_proc = e.slot_cv, e.ctl, e.proc
        out, threads = self.waiters(3)
        self.kill()
        restarter = threading.Thread(target=e.restart)               # what ensure_loaded does for the next request
        restarter.start()
        time.sleep(0.2)
        e.ctl.release()                                              # the request that held the lines is gone
        restarter.join(120)
        self.joined(threads)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.assertIsNot(e.proc, old_proc)
        self.assertIs(e.slot_cv, cv)                                 # the same condition variable and lock
        self.assertIs(e.ctl, ctl)
        self.clean()

    def test_waiters_go_on_with_the_new_engine_2_slots(self):
        self.go_on(2)

    def test_waiters_go_on_with_the_new_engine_4_slots(self):
        self.go_on(4)

    def stays_down(self, slots):
        self.start(slots)
        out, threads = self.waiters(3)
        self.kill()
        self.engine.ctl.release()
        self.joined(threads)
        for i in range(3):
            self.assertEqual(out[i][:2], ("http", 503), out[i])
            self.assertNotIn("list.remove", out[i][2])
            self.assertIn("engine", out[i][2])
        self.clean()
        # the next request starts the engine again and is served
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")
        self.clean()

    def test_waiters_get_a_clean_503_when_the_engine_stays_down_2_slots(self):
        self.stays_down(2)

    def test_waiters_get_a_clean_503_when_the_engine_stays_down_4_slots(self):
        self.stays_down(4)

    # (Lapilli) the fake engine with adapters, as one that says INFO lora=8: a load takes a moment, its tables go to the card, and is refused
    # while a slot runs; a request that names an adapter which is not there is refused too
    PLACES = '''    if " lora=0:" in line and "0" not in globals().setdefault("placed", set()):
        print("ERR lora: no adapter 0. Loaded: none", flush=True)
        continue
    if line.startswith("LORA LOAD "):
        if active:
            print("ERR lora: not while requests are running: the server places adapters between them", flush=True)
            continue
        time.sleep(0.3)
        globals().setdefault("placed", set()).add(line.split()[2])
        print(f"LORA {line.split()[2]} rank=4 tables=1 bytes=10 fingerprint=0123456789abcdef", flush=True)
        continue
'''

    def test_the_adapters_are_placed_before_the_waiters_go_on(self):
        """(Lapilli) The engine dies while two requests wait for a slot. The next request starts it again and places the adapters: the two,
        awake as soon as it is ready, neither run before that nor read an answer meant for it. Before, the server stood still for minutes."""
        fake = test_parallel.FAKE_BATCH.replace('    if line == "STATS":', self.PLACES + '    if line == "STATS":', 1)
        with mock.patch.object(test_parallel, "FAKE_BATCH", fake.replace('print("INFO engine', 'print("INFO lora=8 engine', 1)):
            self.start(2)
        e = self.engine
        self.svc.lora = Adapters([("domain", "a.gguf", 1.0), ("style", "b.gguf", 0.0)])
        for a in self.svc.lora.adapters():
            self.svc.lora.place_one(e, a)
        with e.slot_cv:
            e.slot_busy = [True, True]                               # two long answers
        out, threads = {}, []
        for i in range(2):
            threads.append(threading.Thread(target=self.post, args=(f"question {i}", out, i), daemon=True))
            threads[-1].start()
        deadline = time.time() + 20
        while len(e.admission) < 2 and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(len(e.admission), 2)
        self.kill()
        threads.append(threading.Thread(target=self.post, args=("after", out, 2), daemon=True))
        threads[-1].start()
        self.joined(threads, 15)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.assertEqual([a.name for a in self.svc.lora.adapters()], ["domain", "style"])
        self.clean()

    def test_a_restart_that_fails_wakes_the_waiters(self):
        self.start(2)
        e = self.engine
        out, threads = self.waiters(2)
        self.kill()

        def refuse(*a, **k):
            return REAL_POPEN([sys.executable, "-c", "pass"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True)

        with mock.patch("serve.engine.lifeline.popen", refuse):
            with self.assertRaisesRegex(RuntimeError, r"exited \(code 0\) before it was ready"):
                e.restart(tries=1)
        e.ctl.release()
        self.joined(threads)
        self.assertEqual([out[i][:2] for i in range(2)], [("http", 503)] * 2, out)
        self.clean()

    def killed_mid_read(self, slots, others):
        """The engine dies during a long prompt read (alone or giving way): every request ends at once with a 503."""
        self.start(slots)
        out, threads = {}, []
        threads.append(threading.Thread(target=self.post, args=("LONGREPLY " + "word " * 740, out, "long")))
        threads[0].start()
        time.sleep(0.25)
        for i in range(others):
            th = threading.Thread(target=self.post, args=(f"short {i}", out, i))
            th.start()
            threads.append(th)
            time.sleep(0.05)
        time.sleep(0.1)
        t0 = time.time()
        self.kill()
        self.joined(threads)
        self.assertLess(time.time() - t0, 20)
        self.assertTrue(all(v[0] == "ok" or v[:2] == ("http", 503) for v in out.values()), out)
        self.assertEqual(out["long"][:2], ("http", 503), out)
        self.clean()
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_killed_while_reading_alone(self):
        self.killed_mid_read(2, 0)

    def test_killed_while_reading_with_others_arriving(self):
        self.killed_mid_read(2, 2)

    def test_an_old_request_meets_a_restart_in_progress(self):
        """A request whose engine died while restart() holds the process gets EngineDied, not AttributeError."""
        from serve.engine.errors import EngineDied
        self.start(2)
        self.kill()
        self.engine.close()                                           # what restart() does first
        self.assertIsNone(self.engine.proc)
        self.assertTrue(self.engine.death_note())                    # a sentence, no AttributeError
        self.assertFalse(self.engine.alive())
        with self.assertRaises(EngineDied):
            self.engine._send("STOP")

    def refused(self, slots):
        """The engine refuses a request up front (ERR, then idle): the server answers at once instead of draining a
        DONE that never comes while holding the control lines."""
        self.start(slots)
        out = {}
        t0 = time.time()
        self.post("REFUSEME please", out, 0)
        self.assertLess(time.time() - t0, 20)
        self.assertEqual(out[0][0], "http", out)
        self.assertIn("refused", out[0][2])
        self.clean()
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_an_engine_err_answers_at_once_solo_loop(self):
        self.refused(2)

    def test_an_engine_err_answers_at_once_not_batched(self):
        self.refused(0)

    def test_solo_engine_is_unchanged(self):
        self.start(4, fit=0)                                          # the engine turns batching off
        self.kill()
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")


class SlotsChange(unittest.TestCase):
    """(Lapilli) The page's "Requests served at once" changed while requests wait: they came to an engine of several slots and run on one
    that serves a single request at a time, or the reverse. Each takes the turn as the engine that runs it asks, and counts as running."""
    chat, post, joined = RestartWaiters.chat, RestartWaiters.post, RestartWaiters.joined
    _start, launch, tearDown = RestartWaiters._start, RestartWaiters.start, RestartWaiters.tearDown

    def start(self, slots):
        said = '" text_prompt=1" if fit >= 2 or prefix and fit == 1 else ""'   # alone, the fake engine reads ids only, and a restart keeps what was said
        assert said in test_parallel.FAKE_BATCH
        with mock.patch.object(test_parallel, "FAKE_BATCH", test_parallel.FAKE_BATCH.replace(said, '""')):
            self.launch(slots)
        kept = tempfile.TemporaryDirectory()
        self.addCleanup(kept.cleanup)
        self.svc.page_settings = {"path": str(Path(kept.name) / page.FILE), "native_context": 65536, "context_source": "default",
                                  "vision_source": "default", "arch": "qwen35", "choices": {"slots": {"source": "page"}}}

    def ask(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def raw(self, text, out, i):
        try:
            out[i] = ("ok", self.ask("/v1/completions", {"prompt": text, "max_tokens": 100})["choices"][0]["text"])
        except urllib.error.HTTPError as e:
            out[i] = ("http", e.code, json.loads(e.read().decode())["error"]["message"])
        except Exception as e:      # noqa: BLE001 - reported by the assertions
            out[i] = ("exc", repr(e))

    def until(self, what, seconds=20):
        end = time.monotonic() + seconds
        while not what() and time.monotonic() < end:
            time.sleep(0.005)
        self.assertTrue(what())

    def later(self, *requests):
        threads = [threading.Thread(target=r, daemon=True) for r in requests]
        for th in threads:
            th.start()
        return threads

    def change(self, slots, *requests):
        """The page asks for `slots` requests at once while the engine works; `requests` come then and wait for its restart."""
        with self.svc.fifo:
            self.assertEqual(self.ask("/api/engine-settings", {"slots": slots})["status"], "pending")
            threads = self.later(*requests)
            self.until(lambda: self.svc.status["queued"] == len(requests))
        return threads

    def from_two_to_one(self, send):
        """Before, the first chat took the turn twice, and the server waited for good; the completions ran at once, each reading the other's."""
        self.start(2)
        out = {}
        texts = ("question", "LONGREPLY", "question", "LONGREPLY")
        self.joined(self.change("1", *[lambda i=i, t=t: send(t, out, i) for i, t in enumerate(texts)]), 15)
        self.assertEqual(out, {i: ("ok", LONG if t == "LONGREPLY" else "ok, done.") for i, t in enumerate(texts)})
        self.assertEqual((self.engine.batch, self.svc.fifo.locked(), self.svc.live_reqs), (0, False, {}))

    def test_chats_that_wait_from_two_to_one(self):
        self.from_two_to_one(self.post)

    def test_completions_that_wait_from_two_to_one(self):
        self.from_two_to_one(self.raw)

    def from_one_to_two(self, send):
        """Before, the next change ended the engine under the chats, which it did not see; the completions ran one at a time."""
        self.start(0)
        out = {}
        threads = self.change("2", *[lambda i=i: send("LONGREPLY", out, i) for i in range(2)])
        self.until(lambda: self.engine.slot_busy == [True, True])
        self.assertEqual(self.ask("/api/engine-settings", {"slots": "1"})["status"], "pending")
        self.joined(threads, 15)
        self.assertEqual(out, {i: ("ok", LONG) for i in range(2)})
        self.until(lambda: self.svc.engine_settings()["state"]["status"] == "ok")
        self.assertEqual((self.engine.batch, self.svc.live_reqs), (0, {}))

    def test_chats_that_wait_from_one_to_two(self):
        self.from_one_to_two(self.post)

    def test_completions_that_wait_from_one_to_two(self):
        self.from_one_to_two(self.raw)

    def test_a_change_between_the_wait_and_the_start(self):
        """The change comes when the request has waited and does not count as running yet: it takes the turn of the engine it finds."""
        self.start(2)
        out, real = {}, self.svc._start_request

        def changed_first(*a):
            self.svc._start_request = real
            self.ask("/api/engine-settings", {"slots": "1"})
            self.until(lambda: self.svc.engine_settings()["state"]["status"] == "ok")
            real(*a)
        self.svc._start_request = changed_first
        threads = self.later(lambda: self.post("LONGREPLY", out, "first"))
        self.until(lambda: self.svc.run_state()["state"] == "generating")
        self.joined([*threads, *self.later(lambda: self.post("LONGREPLY", out, "next"))], 15)
        self.assertEqual(out, {k: ("ok", LONG) for k in ("first", "next")})

    def test_a_completion_with_adapters_whose_engine_comes_back_with_one_place(self):
        """The engine ends after a completion's wait and starts again to serve one request at a time: the completion holds the turn by then,
        and reads its adapters again under it. Before, it waited there for the turn it held, and everyone behind it."""
        self.start(2)
        self.svc.lora = Adapters([("domain", "a.gguf", 1.0)])
        out, real = {}, self.svc._load_in_turn

        def ended_first(*a):
            self.svc._load_in_turn = real
            self.engine.proc.kill()
            self.engine.proc.wait(timeout=10)
            exe, args, *rest = self.engine.spawn
            self.engine.spawn = (exe, page.with_choice(args, page.CHOICES["slots"], "1"), *rest)
            return real(*a)
        self.svc._load_in_turn = ended_first
        with mock.patch.object(Adapters, "place_one", return_value=None):
            self.joined(self.later(lambda: self.raw("LONGREPLY", out, "one")), 15)
        self.assertEqual((out, self.engine.batch, self.svc.fifo.locked()), ({"one": ("ok", LONG)}, 0, False))


if __name__ == "__main__":
    unittest.main()
