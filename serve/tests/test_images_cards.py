"""(Lapilli) The Images tab and the chat models' cards. (v0.18) A job borrows its cards from the router (serve/images_cards.py,
on_lent_cards; serve/router_loans.py): every card with one model loaded at a time (the default, even with several registered); with
several loaded at once (--max-loaded-models) its own card, and that one only: the other models go on serving and loading."""
from __future__ import annotations

import json
import threading
import time
import types
import unittest

from serve.engine.errors import EngineDied, GpuBusy, ServerPaused
from serve.router import Router
from serve.service import Service
from serve.tests.images_beside import CARD_MIB, ENGINE_MIB, ME, Beside, SlotEngine
from serve.tests.test_co_resident import CardEngine

PAUSED = "the server is paused; POST /wake to serve requests again"


class OneAtATimeSeveralRegistered(Beside):
    """--max-loaded-models 1 (the default) with several models registered: the one that runs leaves the cards, whatever its own."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 1

    def test_the_model_that_runs_leaves_the_cards(self):
        self.assertEqual((self.router.multi, self.router.max_loaded), (True, 1))
        self.fresh("B")
        job = self.making()
        self.assertEqual((self.up(), self.loaded(), self.router.shown().model), ([], [], "B"))
        self.assertIn("[server] B unloaded: card 0 makes images", self.out.getvalue())
        self.tab.free.set()
        self.made(job)
        self.assertEqual(self.chat("B")[0], 200)        # its next request loads it again
        self.assertEqual(self.story(), [("end", "B"), ("start", ME), ("image", "1"), ("end", ME), ("start", "B")])


class OneAtATimeNoneLoaded(Beside):
    """(v0.18) Several models registered, one at a time, none loaded: the image loads none (the shown one loaded, to end at once)."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 1

    def test_the_image_loads_no_chat_model(self):
        self.assertEqual((self.router.multi, self.loaded()), (True, []))
        self.made(self.image())
        self.assertEqual((self.story(), self.loaded()), ([("start", ME), ("image", "1")], []))
        self.assertEqual(self.chat("B")[0], 200)        # the image server leaves the cards, as before any load
        self.assertEqual(self.story()[2:], [("end", ME), ("start", "B")])

    def test_nor_after_its_model_was_unloaded(self):
        self.fresh("B")
        self.router.unload(self.svcs["B"])
        del self.events[:]
        self.made(self.image())
        self.assertEqual(self.story(), [("start", ME), ("image", "1")])

    def test_a_request_during_the_image_waits_for_it(self):
        job, replies = self.making(), {}
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        time.sleep(0.2)
        self.assertEqual((job.state, self.up()), ("generating", []))
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual((replies["A"][0], self.story()), (200, [("start", ME), ("image", "1"), ("end", ME), ("start", "A")]))


class OneModel(Beside):
    """A router of one model: its engine leaves the cards, whatever its own, and it stays in the books."""
    NAMES = ("A",)
    CARDS = {"A": [1]}
    MAX = 1

    def test_the_model_leaves_the_cards(self):
        self.assertFalse(self.router.multi)
        self.made(self.image())                         # not loaded: nothing ends, nothing loads
        self.assertEqual(self.story(), [("start", ME), ("image", "1")])
        self.fresh("A")
        job = self.making()
        self.assertEqual((self.up(), self.loaded()), ([], ["A"]))
        self.assertEqual(self.router.unload(self.svcs["A"]), "not loaded")
        self.tab.free.set()
        self.made(job)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "2"), ("end", ME), ("start", "A")])


class InLine(Beside):
    """(v0.18) Questions and jobs go in the order they came, on a server started with no option: one model, one answer at a time. A job in
    line passed a question that came during the job before it, and ended the model that was loaded for this question; and it waited for
    ever while questions followed each other."""
    NAMES = ("A",)
    CARDS = {"A": [0]}
    MAX, SLOTS = 1, 0

    def setUp(self):
        super().setUp()
        self.engines["A"].slots = self.SLOTS

    def asked(self, n):
        """`n` questions and jobs have the cards or wait for them, but for the jobs behind another one."""
        self.wait_until(lambda: self.router.running + len(self.queued()) == n)
        time.sleep(0.1)

    def told(self):
        return self.order(("start", "image", "done", "end"))

    def test_a_question_goes_before_the_jobs_not_begun(self):
        self.fresh("A")
        jobs, replies = [self.making()], {}
        jobs += [self.image(), self.image()]
        question = self.chat_later("A", replies)
        self.asked(2)
        self.engines["A"].hold_start = True             # its model takes a moment to load: the next job comes meanwhile
        self.tab.free.set()
        self.wait_until(lambda: ("start", "A") in self.events)
        self.asked(2)
        self.engines["A"].gate.set()
        question.join(10)
        for job in jobs:
            self.made(job)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.told(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A"), ("done", "A"),
                                       ("end", "A"), ("start", ME), ("image", "2"), ("image", "3")])

    def test_a_job_waits_for_the_questions_before_it_only(self):
        self.fresh("A")
        replies = {}
        questions = [self.answering("A", replies, key="before")]
        job = self.image()
        self.asked(2)
        questions += [self.chat_later("A", replies, key=k) for k in ("after", "after too")]
        self.asked(4)
        time.sleep(0.6)
        self.engines["A"].release.set()
        for t in questions:
            t.join(10)
        self.made(job)
        self.assertEqual([r[0] for r in replies.values()], [200] * 3)
        self.assertEqual(self.told(), [("done", "A"), ("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A"),
                                       ("done", "A"), ("done", "A")])

    def test_a_job_cancelled_while_it_waits(self):
        self.fresh("A")
        replies = {}
        questions = [self.answering("A", replies, key="before")]
        job, last = self.image(), self.image()
        self.asked(2)
        questions.append(self.chat_later("A", replies, key="between"))
        self.asked(3)
        self.tab.cancel(job.id)
        self.assertTrue(job.done.wait(10))
        self.assertEqual((job.state, job.error), ("cancelled", "cancelled while waiting for the cards"))
        self.engines["A"].release.set()
        for t in questions:
            t.join(10)
        self.made(last)
        self.assertEqual([r[0] for r in replies.values()], [200] * 2)
        self.assertEqual(self.told(), [("done", "A"), ("done", "A"), ("end", "A"), ("start", ME), ("image", "2")])

    def test_a_pause_while_a_question_and_a_job_wait(self):
        self.fresh("A")
        jobs, replies = [self.making(), self.image()], {}
        question = self.chat_later("A", replies)
        self.asked(2)
        self.assertEqual(self.router.pause(unload=True), "busy")    # an image is being made, and the question was asked before
        self.tab.free.set()
        question.join(10)
        self.made(jobs[0])
        self.made(jobs[1], "failed", PAUSED)
        self.assertEqual(replies["A"][0], 200)
        self.wait_until(self.idle)
        self.assertEqual(self.router.pause(unload=True), "unloaded")
        self.assertEqual((self.told(), self.up(), self.tab.up), ([("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A"),
                                                                 ("done", "A"), ("end", "A")], [], False))


    def test_a_load_goes_in_line_too(self):
        """POST /v1/load during an image: it waits for its end, and goes before the job behind."""
        self.fresh("A")
        jobs, said = [self.making(), self.image()], []
        load = threading.Thread(target=lambda: said.append(self.post("/v1/load", {"model": "A"})), daemon=True)
        load.start()
        self.asked(2)
        self.assertEqual((said, self.up()), ([], []))
        self.tab.free.set()
        load.join(10)
        for job in jobs:
            self.made(job)
        self.assertEqual([s[0] for s in said], [200])
        self.assertEqual(self.told(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A"), ("end", "A"), ("start", ME),
                                       ("image", "2")])

    def test_a_question_refused_during_an_image(self):
        """max-queue, then queue-timeout: 429 and 503, with Retry-After, and the image goes on."""
        def asks():
            c = self.conn()
            try:
                c.request("POST", "/v1/chat/completions", json.dumps({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
                          {"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, r.getheader("Retry-After"), json.loads(r.read())["error"]["code"]
            finally:
                c.close()
        self.fresh("A")
        job, replies = self.making(), {}
        waiting = self.chat_later("A", replies)
        self.asked(2)
        self.router.max_queue = 1
        self.assertEqual(asks(), (429, "5", "rate_limit_exceeded"))
        self.router.max_queue, self.router.queue_timeout = 0, 0.3
        self.assertEqual(asks(), (503, "5", "queue_timeout"))
        self.assertEqual((job.state, replies), ("generating", {}))
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual(replies["A"][0], 200)


class InLineOfSlots(InLine):
    SLOTS = 2


class InLineSeveralRegistered(InLine):
    """--max-loaded-models 1 (the default) with several models registered."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}


class InLineSeveralLoaded(InLineSeveralRegistered):
    MAX = 2


class OneModelOfSlots(Beside):
    """(v0.18) One model, on an engine of slots (--max-running): its answers hold no fifo, and a job cut them."""
    NAMES = ("A",)
    CARDS = {"A": [1]}
    MAX = 1

    def setUp(self):
        super().setUp()
        self.engines["A"].slots = 2

    def test_every_answer_under_way_ends_first(self):
        for n, slots in (("1", 2), ("2", 1)):           # one slot: what Linux gives without --max-running
            with self.subTest(slots=slots):
                self.wait_until(self.idle)              # the round before is over for the router too
                self.router.unload(self.svcs["A"])
                self.engines["A"].slots = slots
                self.fresh("A")
                replies = {}
                writing = [self.answering("A", replies, key=str(k)) for k in range(slots)]
                job = self.image()
                self.wait_until(lambda: job.state != "queued")
                time.sleep(0.2)
                late = self.chat_later("A", replies, key="late")
                time.sleep(0.2)
                self.assertEqual((job.state, self.engines["A"].generating, self.up(), self.queued()), ("waiting", slots, ["A"], ["A"]))
                self.engines["A"].release.set()
                for t in (*writing, late):
                    t.join(10)
                self.made(job)
                self.assertEqual([r[0] for r in replies.values()], [200] * (slots + 1))
                self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", n), ("end", ME), ("start", "A")])
                self.assertEqual((self.up(), self.loaded()), (["A"], ["A"]))

    def test_slots_said_after_the_job_was_asked(self):
        """The engine says its slots once it runs, and the job came before that."""
        engine, replies = self.engines["A"], {}
        engine.held, engine.hold_start = {1, 2}, True
        writing = [self.chat_later("A", replies, key="first")]
        self.wait_until(lambda: ("start", "A") in self.events)
        writing.append(self.chat_later("A", replies, key="second"))
        self.wait_until(lambda: self.router.running + len(self.queued()) == 2)
        job = self.image()
        self.wait_until(lambda: job.state == "waiting")
        engine.gate.set()
        self.wait_until(lambda: engine.generating == 2)
        engine.held.discard(1)
        self.wait_until(lambda: len(replies) == 1)
        time.sleep(0.2)
        self.assertEqual((job.state, engine.generating, self.story()), ("waiting", 1, [("start", "A")]))
        engine.held.clear()
        for t in writing:
            t.join(10)
        self.made(job)
        self.assertEqual([r[0] for r in replies.values()], [200, 200])
        self.assertEqual(self.story(), [("start", "A"), ("end", "A"), ("start", ME), ("image", "1")])


class OneAtATimeOfSlots(OneModelOfSlots):
    """The same with several models registered."""
    NAMES = ("A", "B")
    CARDS = {"A": [1], "B": [0]}

    def test_no_other_model_beside_the_image(self):
        self.fresh("A")
        job, replies = self.making(), {}
        waiting = self.chat_later("B", replies)
        self.wait_until(lambda: self.queued() == ["B"])
        time.sleep(0.2)
        self.assertEqual((job.state, self.up(), self.loaded(), self.router.shown().model), ("generating", [], [], "A"))
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual((replies["B"][0], self.router.shown().model), (200, "B"))
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "B")])


class SeveralAllowed(Beside):
    """--max-loaded-models 2 and one model registered: a job takes its card only, as with several."""
    NAMES = ("A",)
    CARDS = {"A": [1]}

    def test_a_model_on_another_card_goes_on(self):
        self.assertEqual((self.router.multi, self.router.max_loaded), (False, 2))
        self.fresh("A")
        self.making()
        self.assertEqual(self.chat("A")[0], 200)        # card 1 answers while card 0 makes the image
        self.assertEqual(self.story(), [("start", ME), ("image", "1")])

    def test_a_model_on_the_card_leaves_it_and_comes_back(self):
        self.svcs["A"].gpu_indices = [0]
        self.fresh("A")
        job, replies = self.making(), {}
        self.assertEqual(self.up(), [])
        later = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        self.tab.free.set()
        self.made(job)
        later.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A")])


class TwoCards(Beside):
    """A on the card of the images, B on the other."""

    def test_the_card_of_the_images_only(self):
        self.fresh("A", "B")                            # B, on card 1, is the model shown
        job = self.making()
        self.assertEqual((self.up(), self.loaded()), (["B"], ["B"]))    # the engines, and the router's books
        self.assertIn("[server] A unloaded: card 0 makes images", self.out.getvalue())
        self.assertEqual(self.chat("B")[0], 200)        # card 1 answers during the image
        replies = {}
        later = self.chat_later("A", replies)           # card 0: this one waits
        self.wait_until(lambda: self.queued() == ["A"])
        self.assertEqual(self.chat("B")[0], 200)        # and holds nobody back
        self.assertEqual((job.state, replies), ("generating", {}))
        self.tab.free.set()
        self.made(job)
        later.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A")])
        self.assertEqual(self.loaded(), ["B", "A"])

    def test_no_model_on_the_card(self):
        self.made(self.image())                         # nothing loaded: nothing ends, nothing loads
        self.fresh("B")
        self.made(self.image())
        self.assertEqual((self.story(), self.loaded()), ([("image", "2")], ["B"]))

    def test_a_load_on_the_other_card_leaves_the_image_server_alone(self):
        self.made(self.image())
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.story(), [("start", ME), ("image", "1"), ("start", "B")])
        self.made(self.image())                         # it is still there for the next one
        self.assertEqual(self.chat("A")[0], 200)        # its own card: it leaves first
        self.assertEqual(self.story()[3:], [("image", "2"), ("end", ME), ("start", "A")])

    def test_a_running_answer_ends_first(self):
        for n, slots in (("1", 0), ("2", 2)):           # an engine of several slots takes no fifo for an answer
            with self.subTest(slots=slots):
                self.wait_until(self.idle)              # the round before is over for the router too
                self.router.unload(self.svcs["A"])
                self.engines["A"].slots = slots
                self.assertEqual((self.chat("B")[0], self.chat("A")[0], self.engines["A"].batch), (200, 200, slots))
                self.wait_until(self.idle)
                del self.events[:]
                replies = {}
                first = self.answering("A", replies)
                job = self.image()
                self.wait_until(lambda: self.router.loans)
                late = self.chat_later("A", replies, key="late")
                self.wait_until(lambda: self.queued() == ["A"])
                time.sleep(0.3)
                self.assertEqual((job.state, self.engines["A"].generating, self.up()), ("waiting", 1, ["A", "B"]))
                self.engines["A"].release.set()
                first.join(10)
                late.join(10)
                self.assertEqual((replies["A"][0], replies["late"][0]), (200, 200))
                self.made(job)                          # between the two answers
                self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", n), ("end", ME), ("start", "A")])

    def test_cancelled_while_it_waits(self):
        self.fresh("A", "B")
        replies = {}
        running = self.answering("A", replies)
        job = self.image()
        self.wait_until(lambda: job.state == "waiting")
        self.tab.cancel(job.id)
        self.made(job, "cancelled", "cancelled while waiting for the cards")
        self.engines["A"].release.set()
        running.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.wait_until(self.idle)
        self.assertEqual((self.story(), self.loaded()), ([], ["B", "A"]))   # nothing ended
        with self.router.cv:
            self.assertEqual((self.router.running, sum(self.router.busy.values()), len(self.router.busy)), (0, 0, 2))

    def test_a_model_that_cannot_leave_yet(self):
        """Its settings are being applied, or an adapter placed: they hold the fifo with no turn of the router."""
        self.fresh("A")
        self.assertTrue(self.svcs["A"].fifo.acquire(timeout=1))
        try:
            job = self.image()
            self.wait_until(lambda: job.state == "switching")
            time.sleep(0.3)
            self.assertEqual((self.up(), self.loaded(), self.story()), (["A"], ["A"], []))
        finally:
            self.svcs["A"].fifo.release()
        self.made(job)
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1")])

    def test_a_load_that_took_no_turn_is_refused_during_an_image(self):
        self.fresh("B")
        job = self.making()
        with self.assertRaisesRegex(GpuBusy, "^card 0 is working for the Images tab: try again when it is done$"):
            self.svcs["A"].load()
        self.assertEqual((self.tab.up, self.up()), (True, ["B"]))
        self.tab.free.set()
        self.made(job)
        self.svcs["A"].load()                           # the job is done: the image server leaves
        self.assertEqual((self.tab.up, self.up()), (False, ["A", "B"]))


class InService(Beside):
    """The model in service, the one the page writes to, stays the same when an image makes it leave its card."""
    NAMES = ("B", "A", "C")                             # B is the first of the list, on card 1
    CARDS = {"A": [0], "B": [1], "C": [2]}
    MAX = 3

    def shown(self):
        """The model /metrics describes to the page (its next message goes to it), whether /health says it loaded, what is loaded."""
        health = self.get("/health")[1]
        self.assertEqual(self.get("/metrics")[1]["engine"]["model"], health["model"])
        return health["model"], health["loaded"], health["loaded_models"]

    def test_it_stays_the_one_shown(self):
        self.fresh("B", "A")
        job = self.making()
        self.assertEqual(self.shown(), ("A", False, ["B"]))
        self.tab.free.set()
        self.made(job)
        self.made(self.image())                         # a second one: nothing left to end
        self.assertEqual(self.shown(), ("A", False, ["B"]))
        self.assertIs(self.router.service_for(None), None)      # several models, and a client that names none: still a 404
        self.router.lenient = True                      # a server started for one model, its folder's others beside it
        self.assertIs(self.router.service_for(None), self.svcs["A"])
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.shown(), ("A", True, ["B", "A"]))

    def test_until_another_one_is_used(self):
        self.fresh("B", "A")
        self.making()
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.shown(), ("B", True, ["B"]))

    def test_or_it_is_removed(self):
        self.fresh("B", "A")
        self.made(self.image())
        self.assertEqual(self.router.remove(self.svcs["A"]), "removed")
        self.assertEqual(self.shown(), ("B", True, ["B"]))

    def test_a_job_that_did_not_get_the_card_changes_nothing(self):
        self.fresh("B", "A")
        self.assertTrue(self.svcs["A"].fifo.acquire(timeout=1))     # its settings are being applied: it cannot leave
        job = self.image()
        self.wait_until(lambda: job.state == "switching")
        self.tab.cancel(job.id)
        self.made(job, "cancelled", "cancelled while waiting for the cards")
        self.svcs["A"].fifo.release()
        self.assertEqual(self.shown(), ("A", True, ["B", "A"]))
        self.assertEqual(self.router.unload(self.svcs["A"]), "unloaded")
        self.assertEqual(self.shown(), ("B", True, ["B"]))

    def test_the_vram_reserve_reaches_the_models_still_loaded(self):
        self.fresh("B", "A")
        self.making()
        self.assertEqual([r["model"] for r in self.router.vram(512)["models"]], ["A", "B"])
        self.assertEqual([e for e in self.events if e[0] == "vram"], [("vram", "B", 512)])
        self.tab.free.set()
        self.assertEqual(self.chat("A")[0], 200)        # it takes it as it loads
        self.assertIn(("vram", "A", 512), self.events)


class Line(Beside):
    """The order of the requests and of a job, and what another card does meanwhile. A and C on the card of the images."""
    NAMES = ("A", "B", "C", "D")
    CARDS = {"A": [0], "B": [1], "C": [0], "D": [2]}

    def test_first_come_first_served(self):
        self.fresh("A", "B")
        replies = {}
        first = self.answering("A", replies)
        before = self.chat_later("C", replies)          # queued before the job: it goes first
        self.wait_until(lambda: self.queued() == ["C"])
        job = self.image()
        self.wait_until(lambda: self.router.loans)
        after = [self.chat_later(n, replies, key=n + " after") for n in ("A", "C")]
        self.wait_until(lambda: len(self.queued()) == 3)
        self.engines["A"].release.set()
        for t in (first, before, *after):
            t.join(10)
        self.made(job)
        self.assertEqual({k: r[0] for k, r in replies.items()}, dict.fromkeys(("A", "C", "A after", "C after"), 200))
        self.assertEqual(self.story()[:6], [("end", "A"), ("start", "C"), ("end", "C"), ("start", ME), ("image", "1"), ("end", ME)])
        self.assertNotIn("B", [e[1] for e in self.story()])

    def test_a_request_admitted_before_the_job_is_answered_before_it(self):
        """Until this fix the job could end the engine between two requests that already had their turn, and the second one started it
        again behind the router's back: a third engine beside the two allowed."""
        self.fresh("A", "B")
        replies = {}
        first = self.answering("A", replies)
        second = self.chat_later("A", replies, key="second")     # its turn is granted: it waits for the engine's fifo
        self.wait_until(lambda: self.router.running == 2)
        job = self.image()
        self.wait_until(lambda: self.router.loans)
        self.engines["A"].release.set()
        first.join(10)
        second.join(10)
        self.made(job)
        self.assertEqual((replies["A"][0], replies["second"][0]), (200, 200))
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1")])
        self.assertEqual((self.up(), self.loaded()), (["B"], ["B"]))
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual((self.up(), self.loaded()), (["B", "C"], ["B", "C"]))

    def test_the_other_cards_go_on_loading(self):
        """A request for the card of the image, loaded or not, never stops the router's worker."""
        self.fresh("A", "B")
        job, replies = self.making(), {}
        waiting = [self.chat_later(n, replies) for n in ("A", "C")]
        self.wait_until(lambda: sorted(self.queued()) == ["A", "C"])
        self.assertEqual(self.chat("D")[0], 200)        # card 2: loaded and answered during the image
        self.assertEqual((job.state, replies), ("generating", {}))
        self.assertEqual((self.up(), self.loaded()), (["B", "D"], ["B", "D"]))
        self.assertEqual((self.chat("B")[0], self.chat("D")[0]), (200, 200))    # nor holds back the two that are loaded
        self.tab.free.set()
        for t in waiting:
            t.join(10)
        self.made(job)
        self.assertEqual((replies["A"][0], replies["C"][0]), (200, 200))

    def test_two_jobs_let_a_request_through(self):
        self.fresh("A", "B")
        job, replies = self.making(), {}
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        second = self.image()
        self.tab.free.set()
        self.made(job)
        self.made(second)
        waiting.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.story(), [("end", "A"), ("start", ME), ("image", "1"), ("end", ME), ("start", "A"), ("end", "A"),
                                        ("start", ME), ("image", "2")])

    def test_a_model_added_during_an_image_waits_too(self):
        self.fresh("B")
        job, replies = self.making(), {}
        engine = self.engines["E"] = CardEngine(self.engines["A"].reply.tok, "E", self.events)
        engine.model_path = "/packs/E.basalt"
        svc = self.svcs["E"] = Service(engine, self.svcs["A"].tok, self.svcs["A"].template, model_name="E")
        svc.gpu_indices = [0]
        self.router.add(svc)                            # as About > Models does after a download
        waiting = self.chat_later("E", replies)
        self.wait_until(lambda: self.queued() == ["E"])
        time.sleep(0.2)
        self.assertEqual((job.state, engine.up), ("generating", False))
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual(replies["E"][0], 200)


class GivenAway(Beside):
    """POST /pause, /sleep and /wake with a job at the same moment."""

    def test_nothing_starts_on_a_paused_server(self):
        self.fresh("A", "B")
        self.assertEqual(self.router.pause(unload=True), "unloaded")
        self.made(self.image(), "failed", PAUSED)
        self.router.sleep_control(wake=True)
        self.assertEqual(self.router.pause(), "paused")     # a pause alone too, the card empty
        self.made(self.image(), "failed", PAUSED)
        self.assertEqual(self.story(), [("end", "A"), ("end", "B")])
        self.router.sleep_control(wake=True)
        self.made(self.image())

    def test_a_pause_ends_the_wait(self):
        self.fresh("A", "B")
        replies = {}
        running = self.answering("A", replies)
        job = self.image()
        self.wait_until(lambda: self.router.loans)
        self.assertEqual(self.router.pause(unload=True), "busy")    # an answer is being written
        self.made(job, "failed", PAUSED)
        self.engines["A"].release.set()
        running.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.wait_until(self.idle)
        self.assertEqual(self.router.pause(unload=True), "unloaded")
        self.assertEqual((self.story(), self.up()), ([("end", "B"), ("end", "A")], []))

    def test_an_image_being_made_is_finished_first(self):
        self.fresh("A", "B")
        job = self.making()
        self.assertEqual(self.router.pause(unload=True), "busy")
        self.assertEqual((self.up(), self.tab.up), (["B"], True))
        self.assertEqual(self.router.sleep_control(), "busy")
        self.tab.free.set()
        self.made(job)
        self.assertEqual(self.router.pause(unload=True), "unloaded")
        self.assertEqual((self.up(), self.tab.up), ([], False))

    def test_the_other_model_sleeps_and_wakes_during_an_image(self):
        self.fresh("A", "B")
        job = self.making()
        for what, want in ((False, "asleep"), (True, "awake")):
            self.assertEqual(self.router.sleep_model(self.svcs["B"], wake=what), want)
        self.assertEqual(self.router.sleep_model(self.svcs["A"], wake=True), "not loaded")
        self.assertEqual((job.state, self.tab.up, self.engines["A"].up), ("generating", True, False))

    def test_unload_during_a_job(self):
        self.fresh("A", "B")
        self.making()
        self.assertEqual(self.router.unload(self.svcs["A"]), "not loaded")
        self.assertEqual(self.router.unload(self.svcs["B"]), "unloaded")
        self.assertEqual((self.up(), self.loaded(), self.tab.up), ([], [], True))

    def test_a_server_that_stops(self):
        self.fresh("A", "B")
        running = self.answering("A", {})
        job = self.image()
        self.wait_until(lambda: self.router.loans)
        self.router.stop()
        self.made(job, "failed", "the server is stopping")
        self.assertNotIn(("start", ME), self.events)
        self.engines["A"].release.set()
        running.join(10)

    def test_a_job_is_refused_as_a_request_is(self):
        """The same error, word for word, as the one Router.join gives."""
        states = {"paused": True, "slept": [self.svcs["A"]], "_sleep_control": True, "stopping": True}
        for name, value in states.items():
            with self.subTest(name), self.router.cv:
                before = getattr(self.router, name)
                setattr(self.router, name, value)
                try:
                    turn = self.router.join(self.svcs["A"])
                    with self.assertRaises((EngineDied, GpuBusy, ServerPaused)) as refused:
                        self.router.lend({0})
                finally:
                    setattr(self.router, name, before)
                self.assertEqual((type(refused.exception), str(refused.exception)), (type(turn.error), str(turn.error)))
        self.assertEqual((self.router.loans, self.router.running), ((), 0))


class Limits(Beside):
    """max-queue: a request that waits for the card of an image waits like any other."""

    def test_the_queue_is_full(self):
        self.fresh("A", "B")
        self.router.max_queue = 1
        job, replies = self.making(), {}
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        self.assertEqual(self.chat("A")[0], 429)
        self.assertEqual(self.chat("B")[0], 200)
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual(replies["A"][0], 200)


class Pool(Beside):
    """A pool (--gpu-mode pool), a replica on card 0 and one on card 2, leaves them as one model: its replicas share their turns."""

    def pools(self):
        primary = self.svcs["A"]
        second = self.engines["A2"] = SlotEngine(primary.tok, "A2", self.events)
        replica = Service(second, primary.tok, primary.template, model_name="A")
        replica.gpu_index, replica.gpu_indices = 2, [2]
        replica.share_model_state(primary)
        return {primary: [primary, replica]}

    def test_both_replicas_leave_and_come_back(self):
        self.fresh("B", "A")
        self.assertEqual(self.up(), ["A", "B", "A2"])
        job, replies = self.making(), {}
        self.assertEqual((self.up(), self.loaded()), (["B"], ["B"]))
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual((replies["A"][0], self.up(), self.tab.up), (200, ["A", "B", "A2"], False))


    def test_a_replica_between_two_starts_stays_in_the_books(self):
        """New engine settings end its engine, then start another, its fifo held: the unload says busy, and it was forgotten all the same,
        then ran on its card for nobody."""
        self.assertEqual(self.chat("A")[0], 200)
        self.wait_until(self.idle)
        a = self.svcs["A"]
        with a.fifo:
            self.engines["A"].up = False
            self.assertEqual(self.router.unload(a), "busy")
            self.engines["A"].up = True
        self.assertIn(a, self.router.active)
        self.assertEqual(self.router.unload(a), "unloaded")
        self.assertNotIn("A", self.up())


class PoolOneAtATime(Pool):
    """The same with one model at a time: its turn ended the first replica only, and the image began beside the other."""
    NAMES = ("A",)
    MAX = 1
    SLOTS = None

    def test_both_replicas_leave_and_come_back(self):
        if self.SLOTS:
            self.engines["A"].slots = self.engines["A2"].slots = self.SLOTS
        self.fresh("A")
        job, replies = self.making(), {}
        self.assertEqual(self.up(), [])
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        self.tab.free.set()
        waiting.join(10)
        self.made(job)
        self.assertEqual((replies["A"][0], self.up(), self.tab.up), (200, ["A", "A2"], False))


class PoolOfSlots(PoolOneAtATime):
    """And on engines of slots."""
    SLOTS = 2


class Parked(Beside):
    """With the model cache, a model asleep in RAM holds no card: a job leaves it there. It wakes on its card, the driver putting its memory
    back where it was: the image server leaves that card first, as before a load, or the wake never had room."""
    CACHE = 10_000
    NAMES = ("A", "B", "C")
    CARDS = {"A": [0], "B": [1], "C": [2]}

    def parked(self) -> list:
        return [s.model for s in self.router.cache.keys()]

    def park(self, name):
        """`name` asleep in RAM, the others loaded."""
        for n in (name, *(n for n in self.NAMES if n != name)):
            self.assertEqual(self.chat(n)[0], 200)      # the last one needs room: the least recently used is parked
        self.wait_until(self.idle)
        self.assertEqual((self.parked(), self.up()), ([name], [n for n in self.NAMES if n != name]))
        del self.events[:]

    def park_a(self):
        self.park("A")

    def test_it_wakes_where_the_image_server_was(self):
        self.park_a()
        self.made(self.image())                         # the image server stays up, idle, on the card of A
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.story()[-3:], [("sleep", "B"), ("end", ME), ("wake", "A")])
        self.assertEqual((self.up(), self.tab.up), (["A", "C"], False))

    def test_a_request_that_came_before_the_job_wakes_it_first(self):
        self.park_a()
        replies, names = {}, self.up()
        threads = [self.answering(n, replies) for n in names]           # all busy: no room for A yet
        threads.append(self.chat_later("A", replies))
        self.wait_until(lambda: self.queued() == ["A"])
        job = self.image()
        self.wait_until(lambda: job.state == "waiting")
        time.sleep(0.1)
        for n in names:
            self.engines[n].release.set()
        for t in threads:
            t.join(10)
        self.made(job)
        self.assertEqual({n: r[0] for n, r in replies.items()}, dict.fromkeys(self.NAMES, 200))
        self.assertLess(self.story().index(("wake", "A")), self.story().index(("start", ME)))

    def test_a_wake_on_another_card_leaves_the_image_server_alone(self):
        self.park("B")
        self.made(self.image())
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual((self.up(), self.tab.up), (["B", "C"], True))

    def test_a_wake_that_took_no_turn_is_refused_during_an_image(self):
        """An adapter to place on the parked model: it would wake on the card of the image being made."""
        self.park_a()
        job = self.making()
        with self.assertRaisesRegex(GpuBusy, "^card 0 is working for the Images tab: try again when it is done$"):
            self.svcs["A"].lora_change(lambda engines: None)
        self.assertEqual((self.tab.up, self.engines["A"].asleep, self.parked()), (True, True, ["A"]))
        self.tab.free.set()
        self.made(job)
        self.svcs["A"].lora_change(lambda engines: None)
        self.assertEqual((self.tab.up, self.engines["A"].asleep), (False, False))

    def test_the_voice_leaves_only_where_the_wake_lacks_room(self):
        """Set to sit on the card of a parked model (its own choice never goes there): most models wake beside it."""
        left, more = [], CARD_MIB - ENGINE_MIB + 1
        for mib, its_own, status, leaves in ((2000, True, 200, []), (more, True, 200, [[0]]), (more, False, 503, [[0]])):
            with self.subTest(mib=mib, its_own=its_own):
                self.speak(None)
                self.voice_mib = {}
                self.park_a()
                self.voice_mib = {0: mib}               # the voice's, or another program's: that one stays
                self.speak(types.SimpleNamespace(leave=lambda cards: (left.append(cards), self.voice_mib.update(its_own and {0: 0} or {}))))
                del left[:]
                got = self.chat("A")
                self.assertEqual((got[0], left, self.engines["A"].asleep), (status, leaves, status == 503), got)
        self.assertIn("the model cannot wake: GPU 0 needs 20000 MiB and has 19999 MiB free", got[1])

    def test_a_parked_model_stays_parked(self):
        self.park_a()
        self.made(self.image())
        self.assertEqual((self.story(), self.up(), self.parked()), ([("start", ME), ("image", "1")], ["B", "C"], ["A"]))

    def test_one_that_an_adapter_woke_leaves_the_card(self):
        """Its engine runs, and no request loaded it: the books say it is parked still."""
        self.park_a()
        self.svcs["A"].lora_change(lambda engines: None)
        self.assertEqual((self.up(), self.parked(), self.loaded()), (["A", "B", "C"], ["A"], ["B", "C"]))
        replies = {}
        self.svcs["A"].loading = True                   # as while it wakes
        job = self.image()
        self.wait_until(lambda: self.router.loans)
        waiting = self.chat_later("A", replies)
        self.wait_until(lambda: self.queued() == ["A"])
        time.sleep(0.2)
        self.assertEqual((job.state, self.up()), ("waiting", ["A", "B", "C"]))
        self.svcs["A"].loading = False
        self.made(job)
        waiting.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.story()[:4], [("wake", "A"), ("evict", "A"), ("start", ME), ("image", "1")])


    def test_one_that_an_adapter_woke_leaves_them_to_another_program(self):
        """POST /sleep and POST /pause with unload say the cards are free: it had kept its own."""
        for path, body, said in (("/sleep", {}, '"status": "asleep"'), ("/pause", {"unload": True}, '"unload": "unloaded"')):
            with self.subTest(path=path):
                self.park_a()
                self.svcs["A"].lora_change(lambda engines: None)
                self.assertIn("A", self.up())
                status, text = self.post(path, body)
                self.assertEqual((status, said in text), (200, True), text)
                self.assertEqual([n for n in self.up() if not self.engines[n].asleep], [])
                self.assertEqual(self.post("/wake", {})[0], 200)


class ParkedOneAtATime(Parked):
    """The same with one model at a time: the image server is there after each image, and one model of two is parked."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 1

    def test_it_wakes_where_the_image_server_was(self):
        self.park_a()
        self.made(self.image())
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.story(), [("end", "B"), ("start", ME), ("image", "1"), ("end", ME), ("wake", "A")])

    def test_a_wake_on_another_card_leaves_the_image_server_alone(self):
        self.park("B")
        self.made(self.image())
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual((self.up(), self.tab.up), (["B"], True))

    def test_a_parked_model_stays_parked(self):
        self.park_a()
        self.made(self.image())
        self.assertEqual((self.story(), self.parked()), ([("end", "B"), ("start", ME), ("image", "1")], ["A"]))

    test_one_that_an_adapter_woke_leaves_the_card = None    # a job ends the model in service only, as always


class Loans(unittest.TestCase):
    """serve/router_loans.py on a bare router."""

    def router(self, *cards):
        """Its models, one on each of `cards`, none loaded."""
        return Router([type("S", (), {"gpu_indices": [c], "model": f"M{c}", "loading": False, "loaded": lambda s: False,
                                      "engine": None})() for c in cards], max_loaded=2)

    def test_a_swap_or_an_unload_under_way_on_the_card_goes_first(self):
        router = self.router(0, 1)
        here, elsewhere = router.services
        loan = router.lend({0})
        for swap, unloading, idle in ((None, None, True), ({"svc": here, "victims": []}, None, False), (None, here, False),
                                      ({"svc": elsewhere, "victims": [here]}, None, False), ({"svc": elsewhere, "victims": []}, None, True),
                                      (None, elsewhere, True)):
            router.swap, router._unloading = swap, unloading
            self.assertEqual(router.wait_idle(loan, 0), idle, (swap, unloading))
        router.swap = router._unloading = None

    def test_the_cards_are_had_once_no_engine_runs_there(self):
        """Whatever the books say: this one runs, and they do not have it."""
        router = self.router(0, 1)
        svc = router.services[0]
        svc.engine, svc.loaded = type("E", (), {"unload": lambda e: None})(), lambda: True
        loan = router.lend({0})
        self.assertEqual((router.take(loan), loan.held, router.lent(svc)), (False, False, False))
        svc.loaded = lambda: False
        self.assertEqual((router.take(loan), loan.held, router.lent(svc)), (True, True, True))

    def test_two_jobs_on_one_card_follow_each_other(self):
        router = self.router(0)
        first, second, other = router.lend({0}), router.lend({0, 1}), router.lend({2})
        self.assertTrue(router.wait_idle(first, 0))
        self.assertFalse(router.wait_idle(second, 0))
        self.assertTrue(router.wait_idle(other, 0))
        timer = threading.Timer(0.1, router.give_back, [first])
        timer.start()
        self.assertTrue(router.wait_idle(second, 5))
        for loan in (second, other):
            router.give_back(loan)
        self.assertEqual((router.loans, router.running, dict(router.busy)), ((), 0, {}))


if __name__ == "__main__":
    unittest.main()
