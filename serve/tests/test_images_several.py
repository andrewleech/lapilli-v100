"""(Lapilli, v0.18) The Images tab on several cards (--images-card 0,1) beside the chat models: a batch shared between its cards, jobs side by
side, and what holds the next job back (Images._next, CardLoans.beside). What sd-server is asked: test_images.py, TwoCards."""
from __future__ import annotations

import threading
import time
import unittest

from serve.engine.errors import GpuBusy
from serve.tests.images_beside import ME, Beside, number

PAUSED = "the server is paused; POST /wake to serve requests again"
CARD_0, CARD_1 = f"{ME} 0", f"{ME} 1"                   # their sd-servers, in `events`


class Several(Beside):
    """Two cards for the images."""
    CARD = "0,1"

    def side_by_side(self):
        """Two images that go on, one on each card, and a third job in the queue."""
        jobs = [self.making(), self.image()]
        self.wait_until(lambda: jobs[1].state == "generating")
        jobs.append(self.image())
        time.sleep(0.1)
        self.assertEqual([j.state for j in jobs], ["generating", "generating", "queued"])
        return jobs

    def ends(self, job):
        """This job's image ends, and the others go on, for longer than an idle card waits before it looks again."""
        self.tab.let.add(number(job))
        self.assertTrue(job.done.wait(10), job.state)
        self.assertEqual((job.state, job.error), ("completed", None))
        time.sleep(0.7)

    def later(self, path, body, said):
        """A request from its own thread; its status and its answer go to `said`."""
        thread = threading.Thread(target=lambda: said.append(self.post(path, body)), daemon=True)
        thread.start()
        return thread

    def told(self):
        return self.order(("start", "image", "done", "end"))


class OneModelOnBoth(Several):
    """A server started with that option alone: one model, on both cards, one answer at a time."""
    NAMES = ("A",)
    CARDS = {"A": [0, 1]}
    MAX = 1
    BEGUN = [("end", "A"), ("start", CARD_0), ("image", "1 on 0"), ("start", CARD_1), ("image", "2 on 1")]
    LEFT = [("end", CARD_0), ("end", CARD_1)]
    THIRD = [("end", "A"), ("start", CARD_0), ("image", "3 on 0")]

    def test_a_batch_is_shared(self):
        self.fresh("A")
        self.made(self.image(3))
        self.assertEqual(set(self.told()), {("end", "A"), ("start", CARD_0), ("image", "1 on 0"), ("start", CARD_1), ("image", "1 on 1")})

    def test_the_card_that_is_done_takes_the_next_job(self):
        self.fresh("A")
        first, second, third = self.side_by_side()
        self.ends(second)
        self.assertEqual((first.state, third.state), ("generating", "generating"))
        self.tab.free.set()
        self.made(first)
        self.made(third)
        self.assertEqual(self.told(), [*self.BEGUN, ("image", "3 on 1")])

    def before_the_third(self, done, ask):
        """Something that waits for the model, asked for during two images: it waits for both, and goes before the third job."""
        self.fresh("A")
        jobs = self.side_by_side()
        thread = ask()
        self.wait_until(lambda: self.queued() == ["A"])
        self.ends(jobs[done])
        self.assertEqual((jobs[1 - done].state, jobs[2].state, self.told()), ("generating", "queued", self.BEGUN))
        self.tab.free.set()
        thread.join(10)
        for job in jobs:
            self.made(job)

    def test_a_question_goes_before_the_jobs_not_begun(self):
        replies = {}
        self.before_the_third(0, lambda: self.chat_later("A", replies))
        self.assertEqual((replies["A"][0], self.told()), (200, [*self.BEGUN, *self.LEFT, ("start", "A"), ("done", "A"), *self.THIRD]))

    def test_whichever_card_is_done_first(self):
        replies = {}
        self.before_the_third(1, lambda: self.chat_later("A", replies))
        self.assertEqual((replies["A"][0], self.told()), (200, [*self.BEGUN, *self.LEFT, ("start", "A"), ("done", "A"), *self.THIRD]))

    def test_a_load_too(self):
        said = []
        self.before_the_third(0, lambda: self.later("/v1/load", {}, said))
        self.assertEqual(([s[0] for s in said], self.told()), ([200], [*self.BEGUN, *self.LEFT, ("start", "A"), *self.THIRD]))

    def test_a_pause(self):
        """The two images go on, nothing else begins, and the cards are given away after them."""
        self.fresh("A")
        first, second, third = self.side_by_side()
        self.assertEqual(self.router.pause(unload=True), "busy")
        self.ends(first)
        self.assertEqual((second.state, third.state), ("generating", "queued"))
        self.tab.free.set()
        self.made(second)
        self.made(third, "failed", PAUSED)
        self.wait_until(self.idle)
        self.assertEqual(self.router.pause(unload=True), "unloaded")
        self.assertEqual((self.told(), self.up(), self.tab.up), ([*self.BEGUN, *self.LEFT], [], False))

    def test_a_server_that_stops(self):
        first, second, third = self.side_by_side()
        self.tab.close()
        self.assertTrue(third.done.wait(10))
        self.assertEqual((third.state, third.error), ("cancelled", "the server is stopping"))
        self.tab.free.set()
        for job in (first, second):
            self.made(job, "failed", "the image server stopped")
        self.assertFalse(self.tab.up)


class OneModelOnBothOfSlots(OneModelOnBoth):
    """Its answers hold no fifo (--max-running)."""

    def setUp(self):
        super().setUp()
        self.engines["A"].slots = 2


class ModelsBeside(Several):
    """--max-loaded-models 3: a model on each card of the images, one on a third card."""
    NAMES = ("A", "B", "C")
    CARDS = {"A": [0], "B": [1], "C": [2]}
    MAX = 3

    def test_both_models_leave_for_a_job(self):
        self.fresh("A", "B")
        job = self.making()
        self.assertEqual((self.up(), self.loaded()), ([], []))
        self.assertIn("[server] A, B unloaded: card 0,1 makes images", self.out.getvalue())
        for name, card in (("A", 0), ("B", 1)):
            with self.assertRaisesRegex(GpuBusy, f"^card {card} is working for the Images tab: try again when it is done$"):
                self.svcs[name].load()
        replies = {}
        later = self.chat_later("B", replies)
        self.wait_until(lambda: self.queued() == ["B"])
        self.tab.free.set()
        self.made(job)
        later.join(10)
        self.assertEqual(replies["B"][0], 200)
        self.assertEqual(self.story(), [("end", "A"), ("end", "B"), ("start", CARD_0), ("image", "1 on 0"), ("end", CARD_0), ("start", "B")])

    def test_a_request_for_a_third_card_holds_nothing_back(self):
        first, second, third = self.side_by_side()
        replies = {}
        self.engines["C"].hold_start = True             # its model takes a moment to load
        elsewhere = self.chat_later("C", replies)
        self.wait_until(lambda: ("start", "C") in self.events and self.queued() == ["C"])
        self.ends(second)
        self.assertEqual((first.state, third.state, replies), ("generating", "generating", {}))
        self.engines["C"].gate.set()
        elsewhere.join(10)
        self.assertEqual((replies["C"][0], first.state), (200, "generating"))

    def test_one_for_a_card_of_the_images_does(self):
        first, second, third = self.side_by_side()
        replies = {}
        later = self.chat_later("B", replies)
        self.wait_until(lambda: self.queued() == ["B"])
        self.ends(second)
        self.assertEqual((first.state, third.state, replies), ("generating", "queued", {}))
        self.tab.free.set()
        later.join(10)
        self.made(third)
        self.assertEqual(replies["B"][0], 200)
        self.assertEqual(self.told()[4:], [("end", CARD_0), ("end", CARD_1), ("start", "B"), ("done", "B"), ("end", "B"), ("start", CARD_0),
                                           ("image", "3 on 0")])


if __name__ == "__main__":
    unittest.main()
