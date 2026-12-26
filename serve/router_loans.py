"""(Lapilli, v0.18) Cards that the router lends for a while (Router.lend). With several chat models loaded at once (--max-loaded-models), an
image job borrows the card of the image server, and that one only (serve/images_cards.py, on_lent_cards): the models of the other cards
go on serving and loading meanwhile. With one at a time, a job borrows every card: only the router's books say which requests came before
it, and that their answers have ended (those of an engine of several slots, --max-running, hold no fifo).

A loan takes its place in the line of the models on its cards. What was granted or queued before it goes first; from then on it is in
force: a request for one of those models waits in the router's queue until the cards are back, and no swap loads one there. The
router's worker never waits for a loan: it passes over the models held back and goes on with the other cards' loads.
The cards are had (`held`) once nothing runs, loads or is loaded there any more; the engines were ended by Router.unload, so the books
(`active`) say what runs.

The model in service that leaves its card for a job stays the one shown (`away`, Router.shown) until another one is used: the page's next
message, or a request that names no model, goes to it and waits for the card, as with one model loaded at a time.

From its asking to its end a loan counts as a request that runs: POST /pause {"unload": true} and POST /sleep answer "busy", as for a
chat request. A pause that comes before the cards are had ends the wait with the error a new request gets: nothing starts on a paused
server."""
from __future__ import annotations

from serve.engine.errors import EngineDied, GpuBusy, ServerPaused


class Loan:
    """The cards a job asked for (None: every card), the turns queued before it (they go first), the models that left the cards for it."""
    __slots__ = ("cards", "before", "held", "ended")

    def __init__(self, cards):
        self.cards, self.before, self.held, self.ended = None if cards is None else frozenset(cards), [], False, []

    def on(self, cards) -> bool:
        """Whether one of `cards` (None: every card) is lent."""
        return self.cards is None or cards is None or not self.cards.isdisjoint(cards)


class CardLoans:
    """Router's loans. `loans` is replaced, never changed in place, under the router's lock (`cv`)."""
    loans: tuple = ()
    away = None                                         # the model in service that left its card; None once one is used (Router._grant)

    def _away(self):
        """That model, unless About > Models removed it since. Caller holds the lock."""
        return self.away if self.away in self.services else None

    def _on(self, svc, loan: Loan) -> bool:
        """Whether a model uses one of a loan's cards."""
        return loan.on(self.cards(svc))

    def _lent(self, svc) -> bool:
        """Whether a loan holds a model back: it is in force on one of its cards. Caller holds the lock."""
        return any(self._on(svc, loan) and not any(t in self.queue for t in loan.before) for loan in self.loans)

    def _asked(self, svc) -> bool:
        """Whether a queued request keeps a model from being unloaded. One that waits for lent cards does not: the model leaves them
        first. Caller holds the lock."""
        return any(t.svc is svc for t in self.queue) and not self._lent(svc)

    def lent(self, svc) -> bool:
        """Whether a job has one of the cards of a model, or of a replica, now: nothing may load there (give_cards)."""
        with self.cv:
            return any(loan.held and self._on(svc, loan) for loan in self.loans)

    def _closed(self) -> Exception | None:
        """What a new request would get now instead of a turn (Router.join), or None. Caller holds the lock."""
        if self.stopping:
            return EngineDied("the server is stopping")
        if self.paused:
            return ServerPaused("the server is paused; POST /wake to serve requests again")
        if self.slept or self._sleep_control:
            return GpuBusy("GPU control is held; POST /wake before using the model")
        return None

    def lend(self, cards) -> Loan:
        """Ask for `cards` (None: every card), until give_back; raises what a new request would get."""
        loan = Loan(cards)
        with self.cv:
            why = self._closed()
            if why is not None:
                raise why
            loan.before = [t for t in self.queue if self._on(t.svc, loan)]
            self.loans = (*self.loans, loan)
            self.running += 1
            self.busy[loan] = 1
        return loan

    def _idle(self, loan: Loan) -> bool:
        """Whether nothing runs or loads on a loan's cards, and nothing asked for them before it is still to come. Caller holds the
        lock."""
        if any(t in self.queue for t in loan.before):
            return False
        if any(loan.on(other.cards) for other in self.loans[:self.loans.index(loan)]):
            return False
        moving = [] if self._unloading is None else [self._unloading]
        if self.swap is not None:
            moving += [self.swap["svc"], *self.swap["victims"]]
        if any(self._on(s, loan) for s in moving):
            return False
        return not any(self.busy[s] or any(r.loading for r in self.replicas_for(s)) for s in self.services if self._on(s, loan))

    def wait_idle(self, loan: Loan, timeout: float) -> bool:
        """Whether the replies, the loads and the unloads under way on a loan's cards have ended, after up to `timeout` seconds; raises
        when the server pauses or stops meanwhile."""
        with self.cv:
            self.cv.wait_for(lambda: self._closed() is not None or self._idle(loan), timeout)
            why = self._closed()
            if why is not None:
                raise why
            return self._idle(loan)

    def loaded_on(self, loan: Loan) -> list:
        """The models whose engine runs on a loan's cards. One parked in RAM (the model cache) holds no card and stays there, unless an
        adapter placed on it woke it (Service.lora_change), which the books do not say."""
        with self.cv:
            return [s for s in self.services if self._on(s, loan) and any(
                hasattr(r.engine, "unload") and r.loaded() and (s in self.active or getattr(r.engine, "asleep", False) is not True)
                for r in self.replicas_for(s))]

    def end_woken(self) -> bool:
        """End the models the books say are parked in RAM and whose engine runs on its card, woken by an adapter (loaded_on), before
        another program is told that the cards are free. Whether there was one."""
        if self.cache is None:
            return False
        with self.park_lock:
            woken = [s for s in self.cache.keys() if s.loaded() and getattr(s.engine, "asleep", False) is not True]
            for svc in woken:
                self._evict(svc, "another program takes the cards")
        return bool(woken)

    def take(self, loan: Loan) -> bool:
        """End what is loaded on a loan's cards, and have them. False when one of the models cannot leave yet (its last request closes
        its books, its new settings are being applied): the caller asks again."""
        with self.cv:
            there = list(dict.fromkeys([s for s in self.active if self._on(s, loan)] + self.loaded_on(loan)))
            if self.current in there:
                self.away = self.current
        for svc in there:
            result = self.unload(svc)
            if result == "busy":
                return False
            if result == "unloaded":
                loan.ended.append(svc)
        with self.cv:
            why = self._closed()
            if why is not None:
                raise why
            loan.held = self._idle(loan) and not self.loaded_on(loan)
            return loan.held

    def beside(self, loan: Loan, take):
        """Another job on cards that are had, beside one that goes on: what `take` gives, or None when a request waits for these cards, or
        when the server takes none (paused, asleep, stopping). In one step with the books, as lend."""
        with self.cv:
            if self._closed() is None and not any(self._on(t.svc, loan) for t in self.queue):
                return take()
        return None

    def give_back(self, loan: Loan) -> None:
        """The cards are the chat models' again: the requests that waited for them go."""
        with self.cv:
            self.loans = tuple(x for x in self.loans if x is not loan)
            if self.away in self.active:                # it did not leave after all
                self.away = None
            self.running -= 1
            del self.busy[loan]
            self.cv.notify_all()
