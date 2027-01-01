"""(Lapilli, v0.18) Requests, images, pauses, wakes, sleeps, loads and unloads at random (a fixed seed), with several models loaded at once.
A referee stands at every start and every end of an engine and of the image server: never more engines than --max-loaded-models allows,
never two on one card, no answer cut. After each step: the router's books say what runs, no image began while the server was paused, and
nothing holds a card once a pause has given them away."""
from __future__ import annotations

import json
import random
import threading
import time
import unittest

from serve.engine.errors import WakeBlocked
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.tests.images_beside import ME, Beside, Flag, SlotEngine, Tab, number
from serve.tests.test_router import TEMPLATE


class Referee:
    """Who holds each card, told by those who take it; what must never happen goes to `wrong`, at the moment it does."""

    def __init__(self, most: int):
        self.lock, self.most, self.on, self.wrong, self.open = threading.Lock(), most, {}, [], True

    def takes(self, who: str, cards) -> None:
        with self.lock:
            for other, held in self.on.items():
                if held & set(cards):
                    self.say(f"{who} starts on the card of {other}")
            self.on[who] = set(cards)
            chat = sorted({w.rstrip("'") for w in self.on if not w.startswith(ME)})      # A' is a replica of A
            if len(chat) > self.most:
                self.say(f"{chat} run at once, {self.most} allowed")

    def leaves(self, who: str, writing: int = 0) -> None:
        with self.lock:
            self.on.pop(who, None)
            if writing:
                self.say(f"{who} ends in the middle of {writing} answer(s)")

    def say(self, what: str) -> None:
        if self.open:                                   # the end of the test stops everything at once
            self.wrong.append(what)


class SlowEngine(SlotEngine):
    """An engine whose loads, answers and ends take a moment, and pass before the referee."""
    referee = None

    def __init__(self, tok, name, log):
        super().__init__(tok, name, log)
        self.rng = random.Random(name)

    def moment(self, most=0.012):
        time.sleep(self.rng.random() * most)

    def restart(self, tries=3):
        self.referee.takes(self.name, self.cards)
        self.moment()
        super().restart(tries)

    def wake(self, timeout=120.0, vram_check=None):
        self.referee.takes(self.name, self.cards)
        self.moment()
        try:
            super().wake(timeout, vram_check)
        except WakeBlocked as e:
            self.referee.say(f"{self.name} cannot wake: {e}")
            raise

    def left(self):
        self.moment()
        self.referee.leaves(self.name, self.generating)

    def sleep(self, ram_check=None, timeout=120.0):
        super().sleep(ram_check, timeout)
        self.left()

    def unload(self):
        super().unload()
        self.left()

    def discard(self):
        super().discard()
        self.left()

    def generate(self, *args, **kwargs):
        for i, event in enumerate(super().generate(*args, **kwargs)):
            if i % 8 == 0:
                self.moment(0.004)
            yield event


class SlowFlag(Flag):
    def start(self):
        self.tab.referee.takes(self.who, [self.card])
        time.sleep(self.tab.rng.random() * 0.012)
        super().start()

    def stop(self):
        super().stop()
        self.tab.referee.leaves(self.who)


class SlowTab(Tab):
    LANE, referee = SlowFlag, None

    def __init__(self, *args):
        self.rng = random.Random(ME)
        super().__init__(*args)

    def _generate(self, lane, part):
        n = number(part.job)
        self.let.discard(n)
        threading.Timer(self.rng.random() * 0.06, self.let.add, [n]).start()
        return super()._generate(lane, part)


class Mix(Beside):
    """Two models on the card of the images, one on another, one on both."""
    NAMES = ("A", "B", "C", "D")
    CARDS = {"A": [0], "B": [1], "C": [0], "D": [0, 1]}
    SLOTS = {}
    ENGINE, TAB = SlowEngine, SlowTab
    STEPS, SEEDS = 240, (1, 2, 3)
    KINDS = {"chat": 60, "image": 16, "cancel": 3, "load": 8, "unload": 8, "sleep one": 4, "wake one": 4, "pause": 3, "sleep": 1}

    def setUp(self):
        self.referee = Referee(self.MAX)
        super().setUp()
        self.tab.referee = self.referee
        self.tab.free.clear()
        for s in self.router.engines:
            s.engine.referee, s.engine.slots = self.referee, self.SLOTS.get(s.engine.name, 0)
        self.threads, self.jobs, self.said = [], [], []
        self.given, self.had, self.began, self.under_way, self.until = False, False, 0, [], None

    def tearDown(self):
        self.referee.open = False
        super().tearDown()

    def ask(self, kind, path, body):
        """A request from its own thread; its status goes to `said`."""
        def run():
            try:
                self.said.append((kind, *self.post(path, body)))
            except Exception as e:                      # no answer at all: never expected (test_at_random)
                self.said.append((kind, repr(e)))
        self.threads.append(threading.Thread(target=run, daemon=True))
        self.threads[-1].start()

    def step(self, kind, name, unload, steps):
        if kind == "chat":
            self.ask(kind, "/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64})
        elif kind == "image":
            self.jobs.append(self.image(1 if len(self.tab.lanes) == 1 else steps % 3 + 1))
        elif kind == "cancel" and self.jobs:
            self.tab.cancel(self.jobs[-1].id)
        elif kind in ("load", "unload"):
            self.ask(kind, f"/v1/{kind}", {"model": name})
        elif kind in ("sleep one", "wake one"):
            self.ask(kind, "/" + kind.split()[0], {"model": name})
        elif kind in ("pause", "sleep") and self.until is None:     # another program takes the cards, for some steps
            self.until, self.how = steps, kind if kind == "sleep" or not unload else "unload"
            self.take_away()

    def take_away(self):
        """POST /pause or POST /sleep: whether the other program has what it asked for, or is told "busy"."""
        if self.how == "sleep":
            self.said.append(("sleep", *self.post("/sleep", {})))
            self.had = self.said[-1][1] != 409          # 503: no chat model was loaded
            return
        status, body = self.post("/pause", {"unload": self.how == "unload"})
        self.assertEqual(status, 200)
        said = json.loads(body).get("unload")
        with self.router.cv:
            if not self.began:                          # the images whose card was had before the pause go on
                self.began = len(self.events)
                had = any(loan.held for loan in self.router.loans)
                self.under_way = [number(j) for j in self.jobs if had and j.started and not j.done.is_set()]
        self.given = said in ("unloaded", "not loaded")
        self.had = self.given or said is None
        self.said.append((self.how, said))

    def hand_back(self):
        """The other program asks again while it is told "busy", keeps the cards for its steps, then gives them back."""
        if self.until is None:
            return
        if not self.had:
            return self.take_away()
        self.until -= 1
        if self.until > 0:
            return
        self.given = False
        self.said.append(("wake", *self.post("/wake", {})))         # 409 while an answer or an image is under way: asked again
        if not self.router.paused and not self.router.slept:
            self.until, self.began, self.under_way = None, 0, []

    def look(self):
        self.assertEqual(self.referee.wrong, [])
        with self.router.cv:
            if self.router.swap is None and self.router._unloading is None:
                parked = [r.engine.name for r in self.router.cache.keys()] if self.router.cache else []
                runs, books = {n.rstrip("'") for n, e in self.engines.items() if e.up and n not in parked}, {s.model for s in self.router.active}
                if not self.router.multi:               # a router of one model keeps it in its books
                    books &= runs
                self.assertEqual(runs, books)
            if self.router.paused and self.began:
                began = [e[1].split()[0] for e in self.events[self.began:] if e[0] == "image"]
                self.assertEqual([i for i in began if i not in self.under_way], [], "an image began while the server was paused")
        if self.given:
            self.assertEqual(self.referee.on, {}, "a card is held after the pause gave them away")

    def test_at_random(self):
        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                self.run_with(random.Random(seed))
        self.assertEqual({s[1] for s in self.said if s[0] == "chat"} - {200, 503}, set())     # 503: paused, or every model asleep
        self.assertEqual([s for s in self.said if len(s) == 2 and s[0] not in ("pause", "unload")], [])      # a request without an answer
        count = [sum(what(s) for s in self.said) for what in (lambda s: s[:2] == ("chat", 200), lambda s: s == ("unload", "unloaded"))]
        count.append([j.state for j in self.jobs].count("completed"))
        for n, least in zip(count, (60, 1, 8)):         # answers, pauses that gave the cards away, images
            self.assertGreaterEqual(n / len(self.SEEDS), least, count)

    def run_with(self, rng):
        plan = [(rng.choices(list(self.KINDS), list(self.KINDS.values()))[0], rng.choice(self.NAMES), rng.random() < 0.7,
                 rng.randint(2, 7), rng.random() * 0.012) for _ in range(self.STEPS)]
        for *what, wait in plan:
            self.step(*what)
            time.sleep(wait)
            self.look()
            self.hand_back()
        end = time.time() + 60                          # everything asked for ends
        while any(t.is_alive() for t in self.threads) or not all(j.done.is_set() for j in self.jobs) or self.until is not None:
            self.assertLess(time.time(), end, (self.events[-12:], self.queued()))
            self.hand_back()
            time.sleep(0.01)
            self.look()
        self.wait_until(self.idle)
        self.look()
        self.assertEqual((self.router.loans, dict(+self.router.busy)), ((), {}))


class MixWithSlots(Mix):
    """Engines of several slots: their answers hold no fifo. Three cards, three models at once."""
    CARDS = {"A": [0], "B": [1], "C": [0], "D": [2]}
    SLOTS = {"A": 2, "B": 2, "D": 3}
    MAX = 3


class MixOneAtATime(Mix):
    """One model at a time, two of them on engines of slots."""
    SLOTS = {"A": 2, "C": 1}
    MAX = 1


class MixOneModel(Mix):
    """A server started with no option: one model, one answer at a time."""
    NAMES = ("A",)
    CARDS = {"A": [0]}
    MAX = 1


class MixOnTwoImageCards(Mix):
    """--images-card 0,1: batches shared, jobs side by side. The models of both cards leave for them; D is on a third one."""
    CARDS = {"A": [0], "B": [1], "C": [0, 1], "D": [2]}
    CARD, MAX = "0,1", 3


class MixOneAtATimeOnTwoImageCards(MixOneAtATime):
    CARD = "0,1"


class MixWithTheModelCache(Mix):
    """A model that makes room is parked in RAM, and wakes on its card."""
    CACHE = 10_000


class MixOneAtATimeWithTheModelCache(MixOneAtATime):
    CACHE = 10_000


class MixWithAPool(Mix):
    """A is a pool: a replica on card 0, one on card 2."""
    CARDS = {"A": [0], "B": [1], "C": [0], "D": [1]}

    def pools(self):
        primary = self.svcs["A"]
        second = self.engines["A'"] = SlowEngine(primary.tok, "A'", self.events)
        second.model_path = "/packs/A.basalt"
        replica = Service(second, primary.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        replica.gpu_index, replica.gpu_indices = 2, [2]
        replica._sleep_fits = lambda *a, **k: None
        replica.share_model_state(primary)
        return {primary: [primary, replica]}


if __name__ == "__main__":
    unittest.main()
