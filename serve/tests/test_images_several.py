"""(Lapilli, v0.18) The Images tab on several cards (--images-card 0,1) beside the chat models: a batch shared between its cards, jobs side by
side, and what holds the next job back (Images._next, CardLoans.beside, with_room). What sd-server is asked: test_images.py, TwoCards."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from serve import images as I
from serve.engine.errors import GpuBusy
from serve.tests.images_beside import CARD_MIB, ME, Beside, number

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


class Room(Several):
    """A card with no room for the images: the voice, or another program, holds its memory."""
    NAMES = ("A",)
    CARDS = {"A": [0, 1]}
    MAX = 1

    def setUp(self):
        super().setUp()
        self.files_gib = 25
        self.tab._files_size = lambda files: self.files_gib << 30

    def says(self, card):
        return [x for x in self.out.getvalue().splitlines() if x.startswith(f"[server] card {card} makes no image")]

    def test_the_next_job_waits_for_the_card_with_room(self):
        self.voice_mib[1] = 10_000
        first = self.making()
        second = self.image()
        time.sleep(1.2)                                 # the idle card looked at it more than once
        self.assertEqual((second.state, self.told()), ("queued", [("start", CARD_0), ("image", "1 on 0")]))
        self.assertEqual(self.says(1), ["[server] card 1 makes no image for now: 21.5 GiB free, the model's files are 25.0 GiB"])
        self.tab.free.set()
        self.made(first)
        self.made(second)
        self.assertEqual((self.told()[2:], len(self.says(1))), ([("image", "2 on 0")], 1))

    def test_a_batch_stays_on_the_card_with_room(self):
        self.voice_mib[1] = 10_000
        job = self.made(self.image(3))
        self.assertEqual((self.told(), [x.count for x in job.parts]), ([("start", CARD_0), ("image", "1 on 0")], [3]))
        self.voice_mib.clear()
        job = self.made(self.image(3))                  # the voice left
        self.assertEqual((sorted(self.told()[2:]), [x.count for x in job.parts]), ([("image", "2 on 0"), ("image", "2 on 1"), ("start", CARD_1)], [2, 1]))

    def test_the_first_card_may_be_the_one_without(self):
        self.voice_mib[0] = 10_000
        self.made(self.image())
        self.made(self.image(2))
        self.assertEqual(self.told(), [("start", CARD_1), ("image", "1 on 1"), ("image", "2 on 1")])

    def test_as_much_as_the_other_is_enough(self):
        self.voice_mib = {0: 10_000, 1: 10_500}         # neither holds the files: sd-server leaves a part of the model in the RAM on both
        self.assertEqual((len(self.made(self.image(2)).parts), self.says(0), self.says(1)), (2, [], []))

    def test_room_for_the_files_is_enough(self):
        self.voice_mib[1] = 10_000
        for self.files_gib, shares in ((17, 2), (22, 1)):
            self.assertEqual(len(self.made(self.image(2)).parts), shares)
            self.tab.stop()
        self.assertEqual(self.says(1), ["[server] card 1 makes no image for now: 21.5 GiB free, the model's files are 22.0 GiB"])

    def test_a_memory_that_cannot_be_read(self):
        for known, shares in (((), 2), ((0,), 1)):      # nothing says it: as if there were room; one card alone does: the other may not be there
            with self.subTest(known=known), mock.patch("serve.util.vram.free_mib", lambda c: self.free_mib(c) if c in known else None):
                self.assertEqual(len(self.made(self.image(2)).parts), shares)
                self.tab.stop()
        self.assertEqual(self.says(1), ["[server] card 1 makes no image for now: its memory cannot be read"])

    def test_the_memory_of_the_model_that_left_is_waited_for(self):
        for how, seconds in (("all at once", 0.6), ("little by little", 1.6)):
            with self.subTest(how):
                self.fresh("A")
                back, said = [], []

                def late(card):
                    """Card 1 gives its memory back a moment after the engine ended."""
                    if card == 1 and ("end", "A") in self.events:
                        back.append(back[0] if back else time.monotonic() + seconds)
                        left = max(0.0, back[0] - time.monotonic()) / seconds
                        said.append(int(20_000 * (left if how == "little by little" else left > 0)))
                        return CARD_MIB - said[-1]
                    return self.free_mib(card)
                with mock.patch("serve.util.vram.free_mib", late):
                    job = self.made(self.image(2))
                self.assertEqual(([x.count for x in job.parts], self.says(1)), ([1, 1], []))
                self.assertGreater(said[0], 19_000)

    def test_a_memory_that_another_program_holds_is_not_waited_for_long(self):
        self.voice_mib[1] = 10_000
        self.fresh("A")
        looks = []
        with mock.patch("serve.util.vram.free_mib", lambda c: (looks.append(time.monotonic()), self.free_mib(c))[1]):
            job = self.made(self.image(2))
        self.assertEqual([x.count for x in job.parts], [2])
        self.assertLess(looks[-1] - looks[0], 2)

    def test_the_one_that_has_the_model_goes_first(self):
        self.voice_mib[0] = 10_000
        self.made(self.image())
        self.voice_mib = {}
        self.made(self.image())
        self.assertEqual(self.told(), [("start", CARD_1), ("image", "1 on 1"), ("image", "2 on 1")])

    def test_whatever_its_room_was_when_it_started(self):
        self.voice_mib = {0: 10_000, 1: 10_000}
        self.made(self.image())
        self.voice_mib = {}                             # card 1 has more now, but it would read the files again
        self.made(self.image())
        self.assertEqual(self.told(), [("start", CARD_0), ("image", "1 on 0"), ("image", "2 on 0")])

    def test_what_its_own_sd_server_holds_does_not_count(self):
        files = self.tab.files()
        with mock.patch.object(self.tab, "files", lambda: {**files, "base": files["turbo"]}):
            self.made(self.image())
            job = self.made(self.tab.submit(I.check({"prompt": "a fox", "model": "base", "count": 2})))
        self.assertEqual(([x.lane.card for x in job.parts], self.says(0)), ([0, 1], []))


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
