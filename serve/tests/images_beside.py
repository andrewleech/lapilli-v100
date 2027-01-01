"""(Lapilli) The Images tab beside the chat models, for the tests: its jobs, its queue and its worker are the real ones (serve/images.py),
sd-server is a flag, one on each of its cards; the chat models run on the scripted engines of test_co_resident. What both sides start and end goes to `events`."""
from __future__ import annotations

import threading
import time
from unittest import mock

from serve import images as I
from serve.engine.errors import WakeBlocked
from serve.images_cards import give_cards
from serve.tests import test_co_resident
from serve.tests.test_co_resident import CardEngine, CoResident

ME = "images"                                           # sd-server, in `events`; "images 0", "images 1" with several cards
CARD_MIB, ENGINE_MIB = 32_000, 20_000                   # a card, and what an engine or the image server holds of it


class SlotEngine(CardEngine):
    """An engine of `slots` slots (0: one answer at a time), which it says once it runs, as the real one does. The answers whose number is
    in `held` do not end. It wakes only where its memory is free again, as the real one."""
    slots, cards = 0, ()

    def __init__(self, *args):
        super().__init__(*args)
        self.held, self.begun = set(), 0

    def restart(self, tries=3):
        self.batch = 0
        super().restart(tries)
        self.batch = self.slots

    def sleep(self, ram_check=None, timeout=120.0):
        super().sleep(ram_check, timeout)
        self.parked = dict.fromkeys(self.cards, ENGINE_MIB)

    def wake(self, timeout=120.0, vram_check=None):
        why = vram_check(self.parked) if vram_check is not None else None
        if why is not None:
            raise WakeBlocked(why)
        super().wake(timeout, vram_check)

    def queue_depth(self):                              # for /v1/status
        return 0

    def slot_view(self):
        return None

    def generate(self, *args, **kwargs):
        self.begun += 1
        mine = self.begun
        for event in super().generate(*args, **kwargs):
            while mine in self.held:
                time.sleep(0.01)
            yield event


class Flag(I.Lane):
    """One card's sd-server."""
    up = False

    def __init__(self, tab, lane, who):
        super().__init__(lane.cfg, lane.card, lane.port - lane.cfg.port)
        self.tab, self.who = tab, who

    def alive(self) -> bool:
        return self.up

    def check_port(self) -> None:
        """It has no port: that of the machine these tests run on may be a real image server's."""

    def start(self) -> None:
        self.tab.events.append(("start", self.who))
        self.up, self.state = True, "ready"

    def stop(self) -> None:
        if self.up:
            self.tab.events.append(("end", self.who))
        self.up, self.state = False, "stopped"


class Tab(I.Images):
    """The tab on its card, or on several. While `free` is clear, the images being made go on, but for those of the jobs in `let`; one whose
    server was stopped meanwhile fails."""
    LANE = Flag

    def __init__(self, router, card, events: list):
        self.events, self.free, self.let = events, threading.Event(), set()
        self.free.set()
        super().__init__(I.ImagesConfig(server="sd-server", models="models", card=card), router)
        self.lanes = [self.LANE(self, x, f"{ME} {x.card}" if len(self.lanes) > 1 else ME) for x in self.lanes]

    @property
    def up(self) -> bool:
        return self._alive()

    def files(self) -> dict:
        return {"turbo": {"diffusion_model": "t", "llm": "l", "vae": "v"}}

    def _generate(self, lane, part) -> tuple:
        job, n = part.job, number(part.job)
        if not lane.alive():
            job.state = "starting"
            lane.start()
        lane.model = job.params["model"]
        self.events.append(("image", f"{n} on {lane.card}" if len(self.lanes) > 1 else n))
        job.state = "generating"
        while not self.free.wait(0.01) and n not in self.let:
            if job.cancel:
                return "cancelled", "cancelled"
        return ("completed", None) if lane.alive() else ("failed", "the image server stopped")


def number(job) -> str:
    """A job's number, in the order they were asked for."""
    return job.id.split("-")[1]


class Beside(CoResident):
    """Models A and B on their cards, the tab on `CARD`."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 2
    CARD = 0
    ENGINE, TAB = SlotEngine, Tab

    def setUp(self):
        with mock.patch.object(test_co_resident, "CardEngine", self.ENGINE):
            super().setUp()
        self.voice_mib = {}
        free = mock.patch("serve.util.vram.free_mib", self.free_mib)
        free.start()
        self.addCleanup(free.stop)
        self.tab = self.router.images = self.TAB(self.router, self.CARD, self.events)
        self.speak(None)

    def speak(self, voice):
        """The voice beside them, or none."""
        self.router.voice = voice
        for s in self.router.engines:
            s.engine.cards, s.WAKE_VRAM_WAIT_S = s.gpu_indices, 0.6
            give_cards(self.router, s)                  # as serve/server.py does for each model

    def free_mib(self, card):
        held = sum(e.up and not e.asleep and card in e.cards for e in self.engines.values()) + any(x.up and x.card == card for x in self.tab.lanes)
        return CARD_MIB - ENGINE_MIB * held - self.voice_mib.get(card, 0)

    def tearDown(self):
        self.tab.free.set()
        super().tearDown()
        self.tab.close()

    def fresh(self, *names):
        """`names` loaded, in that order (the last one shown), no request running, the events cleared."""
        for name in names:
            self.assertEqual(self.chat(name)[0], 200)
        self.wait_until(self.idle)
        self.assertEqual(self.loaded(), list(names))
        del self.events[:]

    def image(self, count=1):
        """A job as the page asks for one."""
        return self.tab.submit(I.check({"prompt": "a fox", "count": count}))

    def making(self, count=1):
        """A job whose image goes on until `self.tab.free` is set."""
        self.tab.free.clear()
        job = self.image(count)
        self.wait_until(lambda: job.state == "generating" or job.done.is_set())
        self.assertEqual((job.state, job.error), ("generating", None))
        return job

    def made(self, job, state="completed", error=None):
        self.assertTrue(job.done.wait(10), job.state)
        self.assertEqual((job.state, job.error), (state, error))
        self.wait_until(lambda: not self.router.loans)
        return job

    def answering(self, name, replies, key=None):
        """A chat request whose answer goes on until the engine's `release` is set."""
        self.engines[name].release.clear()
        before = self.engines[name].generating
        thread = self.chat_later(name, replies, key=key)
        self.wait_until(lambda: self.engines[name].generating == before + 1)
        return thread

    def up(self) -> list:
        """The engines that hold their cards."""
        return [n for n, e in self.engines.items() if e.up and not e.asleep]

    def story(self) -> list:
        """What started, made an image and ended, in order."""
        return self.order(("start", "image", "end", "sleep", "wake", "evict"))
